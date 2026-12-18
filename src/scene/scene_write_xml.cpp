/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene_write_xml.h"

#include <stdio.h>

#include <algorithm>
#include <iterator>
#include <sstream>
#include <unordered_map>

#include "scene/node_write_xml.h"

//#include "scene/alembic.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/image.h"
#include "scene/hair.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/image_vdb.h"

#include "subd/patch.h"
#include "subd/split.h"

//#include "util/foreach.h"
#include "util/path.h"
#include "util/projection.h"
#include "util/progress.h"
#include "util/transform.h"
#include "util/xml.h"
#include "util/string.h"

#include <OpenImageIO/imageio.h>
#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/filesystem.h>

#ifdef WITH_OPENVDB
#	include <openvdb/io/Stream.h>
#endif

#include "graph/node_xml_util.h"

#define ADD_ATTR(name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = attr.name;

#define ADD_ATTR_ENUM(name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = enum_to_str(attr.name);

#define ADD_ATTR_STR(name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = attr.name.c_str();

#define ADD_ATTR_DTYPE(type, name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = type.name;

#define ADD_ATTR_DTYPE_DESC(type, name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = typedesc_to_cstr(type);

#define ADD_ATTR_TYPE_DESC(name) \
			xml_attribute attr_##name = node_attribute.append_attribute(#name); \
			attr_##name = typedesc_to_cstr(attr.name);

CCL_NAMESPACE_BEGIN

/* XML writing state */

struct XMLWriteState : public XMLWriter {
	Scene* scene;      /* Scene pointer. */
	/* The XML text is streamed: the children of <cycles> are printed to this file and removed
	 * from the document every XML_FLUSH_NODES nodes, so the whole document (tens of millions of
	 * objects for Moana) is never held in memory. */
	std::ofstream* xml = nullptr;
	size_t pending = 0;
	/* Offsets of the image pixels in the binary file, by device image. */
	std::unordered_map<const void*, string> image_offsets;

	XMLWriteState() :
		scene(NULL)
	{
	}
};

static const size_t XML_FLUSH_NODES = 4096;

static void xml_write_full_precision_transform(xml_node xnode, const char* socket_name,
                                               const Transform& tfm);

/* Prints the children of the root node (<cycles>) to the XML file and removes them. */
static void xml_flush(XMLWriteState& state, xml_node root, bool force = false)
{
	if (!force && ++state.pending < XML_FLUSH_NODES) {
		return;
	}
	state.pending = 0;
	for (xml_node child = root.first_child(); child;) {
		xml_node next = child.next_sibling();
		child.print(*state.xml, "\t", PUGIXML_NAMESPACE::format_default,
		            PUGIXML_NAMESPACE::encoding_auto, 1);
		root.remove_child(child);
		child = next;
	}
}

template<typename T>
string write_vector_to_binary_file(XMLWriter& writer, const vector<T>& data)
{
	std::stringstream ss;
	ss << writer.offset;

	// Write the size of the vector first
	size_t data_size = data.size();
	writer.file.write(reinterpret_cast<const char*>(&data_size), sizeof(size_t));
	writer.offset += sizeof(size_t);

	// Write the actual data to the file
	writer.file.write(reinterpret_cast<const char*>(data.data()), data_size * sizeof(T));
	writer.offset += data_size * sizeof(T);

	return ss.str();
}

void save_image_to_memory(device_image* dt, vector<char>& output_buffer) {
#if 0
	TypeDesc image_type;
	switch (dt->data_type) {
	case ImageDataType::IMAGE_DATA_TYPE_FLOAT4:
	case ImageDataType::IMAGE_DATA_TYPE_FLOAT:
		image_type = TypeDesc::FLOAT;
		break;
	case ImageDataType::IMAGE_DATA_TYPE_BYTE4:
	case ImageDataType::IMAGE_DATA_TYPE_BYTE:
		image_type = TypeDesc::UCHAR;
		break;
	case ImageDataType::IMAGE_DATA_TYPE_HALF4:
	case ImageDataType::IMAGE_DATA_TYPE_HALF:
		image_type = TypeDesc::HALF;
		break;
	case ImageDataType::IMAGE_DATA_TYPE_USHORT4:
	case ImageDataType::IMAGE_DATA_TYPE_USHORT:
		image_type = TypeDesc::USHORT;
		break;
	default:
		std::cerr << "Wrong image type" << std::endl;
		return;
	}

	int width = dt->data_width;
	int height = dt->data_height;
	int channels = dt->data_elements;
	ImageSpec spec(width, height, channels, image_type);

	// Use OpenImageIO's ImageBuf for flipping
	ImageBuf img_buf(spec, dt->host_pointer);
	ImageBuf flipped_buf;
	if (!ImageBufAlgo::flip(flipped_buf, img_buf)) {
		std::cerr << "Error flipping the image" << std::endl;
		return;
	}

	// Create an in-memory image writer using IOVecOutput
	std::unique_ptr<ImageOutput> image_output = ImageOutput::create("image.exr");
	if (!image_output) {
		std::cerr << "Failed to create image output for memory buffer" << std::endl;
		return;
	}

	std::vector<unsigned char> io_buffer;
	Filesystem::IOVecOutput io_vec_output(io_buffer);
	//void* ptr = &io_vec_output;
	//spec.attribute("oiio:ioproxy", TypeDesc::PTR, &ptr);
	image_output->set_ioproxy(&io_vec_output);
	image_output->open("image.exr", spec);

	if (!image_output->write_image(image_type, flipped_buf.localpixels())) { //flipped_buf
		std::cerr << "Error writing image" << std::endl;
		return;
	}
	image_output->close();
#endif

#if 0
	struct TempMetaData {
		int width;
		int height;
		int channels;
		TypeDesc image_type;
	};
	TempMetaData temp_meta_data;
	temp_meta_data.width = width;
	temp_meta_data.height = height;
	temp_meta_data.channels = channels;
	temp_meta_data.image_type = image_type;	

	// Get the buffer as a vector<char>
	output_buffer.resize(sizeof(TempMetaData));
	memcpy(output_buffer.data(), &temp_meta_data, sizeof(TempMetaData));

	output_buffer.insert(output_buffer.end(), io_buffer.begin(), io_buffer.end());
	//output_buffer.assign(io_buffer.begin(), io_buffer.end());
#endif

	output_buffer.resize(dt->memory_size());
	memcpy(output_buffer.data(), dt->host_pointer, dt->memory_size());
}

/* Attribute Reading */

void scene_write_xml_int(int value, xml_node node, const char* name)
{
	xml_attribute attr = node.append_attribute(name);

	attr.set_value(value);
}

void scene_write_xml_int_array(vector<int>& value, xml_node node, const char* name)
{
	xml_attribute attr = node.append_attribute(name);

	std::ostringstream oss;

	for (size_t i = 0; i < value.size(); ++i) {
		if (i != 0 && i != value.size() - 1) {
			oss << ";"; // Add separator before each number except the first and the last
		}
		oss << value[i];
	}

	attr.set_value(oss.str().c_str());
}

void scene_write_xml_float(float value, xml_node node, const char* name)
{
	xml_attribute attr = node.append_attribute(name);

	attr.set_value(value);
}

void scene_write_xml_float_array(vector<float>& value, xml_node node, const char* name)
{
	xml_attribute attr = node.append_attribute(name);

	std::ostringstream oss;

	for (size_t i = 0; i < value.size(); ++i) {
		if (i != 0 && i != value.size() - 1) {
			oss << ";"; // Add separator before each number except the first and the last
		}
		oss << value[i];
	}

	attr.set_value(oss.str().c_str());
}

void scene_write_xml_float3(float3 value, xml_node node, const char* name)
{
	vector<float> array;
	array.push_back(value[0]);
	array.push_back(value[1]);
	array.push_back(value[2]);

	scene_write_xml_float_array(array, node, name);
}

void scene_write_xml_float3_array(vector<float3>& value, xml_node node, const char* name)
{
	vector<float> array;

	for(float3 v: value) {
		array.push_back(v[0]);
		array.push_back(v[1]);
		array.push_back(v[2]);
	}

	scene_write_xml_float_array(array, node, name);
}

void scene_write_xml_float4(float4 value, xml_node node, const char* name)
{
	vector<float> array;
	array.push_back(value[0]);
	array.push_back(value[1]);
	array.push_back(value[2]);
	array.push_back(value[3]);

	scene_write_xml_float_array(array, node, name);
}

void scene_write_xml_string(string str, xml_node node, const char* name)
{
	xml_attribute attr = node.append_attribute(name);
	attr.set_value(str.c_str());
}

//bool scene_write_xml_equal_string(xml_node node, const char* name, const char* value)
//{
//	xml_attribute attr = node.append_attribute(name);
//
//	if (attr) {
//		return string_iequals(attr.value(), value);
//	}
//
//	return false;
//}

/* Camera */

//void scene_write_xml_camera(Scene* scene, xml_node node)
//{
//	Camera* cam = scene->camera;
//
//	int width = cam->get_full_width(), height = cam->get_full_height();
//	scene_write_xml_int(width, node, "width");
//	scene_write_xml_int(height, node, "height");
//
//	//cam->set_full_width(width);
//	//cam->set_full_height(height);
//
//	xml_write_node(cam, node);
//
//	//cam->set_matrix(state.tfm);
//
//	//cam->need_flags_update = true;
//	//cam->update(state.scene);
//}

/* Alembic */

//#ifdef WITH_ALEMBIC
//void scene_write_xml_alembic(XMLReadState& state, xml_node graph_node)
//{
//    AlembicProcedural* proc = state.scene->create_node<AlembicProcedural>();
//    xml_write_node(state, proc, graph_node);
//
//    for (xml_node node = graph_node.first_child(); node; node = node.next_sibling()) {
//        if (string_iequals(node.name(), "object")) {
//            string path;
//            if (scene_write_xml_string(&path, node, "path")) {
//                ustring object_path(path, 0);
//                AlembicObject* object = static_cast<AlembicObject*>(
//                    proc->get_or_create_object(object_path));
//
//                array<Node*> used_shaders = object->get_used_shaders();
//                used_shaders.push_back_slow(state.shader);
//                object->set_used_shaders(used_shaders);
//            }
//        }
//    }
//}
//#endif

/* Shader */

/* The pixels of the image of an image or environment texture node, in the device layout
 * (ImageCache::load_image_full), to the binary file; the "filename" socket of the node gets
 * their offset and the node the metadata the reader needs to load them. Only possible after
 * the images were loaded (end of Scene::device_update). */
static void xml_write_image_node(XMLWriteState& state, xml_node xnode, ImageHandle& handle);
static void xml_write_shader_graph_links(Shader* shader, xml_node xml_root);

/* Set by scene_write_xml_begin(): the image nodes of the shader graphs, written before the
 * images were loaded, whose pixels are added by scene_write_xml_file(). */
struct XMLPendingImage {
	xml_node xnode;
	ImageHandle handle;
};
static vector<XMLPendingImage>* xml_pending_images = nullptr;

void scene_write_xml_shader_graph(XMLWriteState& state, Shader* shader, xml_node xml_root)
{
	//xml_node graph_node = xml_root;// .append_child(shader->type->name.c_str());
	//xml_write_node(shader, graph_node);

	for(ShaderNode * node: shader->graph->nodes) {
		if (node->name == "output")
			continue; // skip

		//xml_node xml_node = xml_root.append_child(node->type->name.c_str());
		xml_node xnode = xml_write_node(state, node, xml_root);
		if (node->type->name == "image_texture" || node->type->name == "environment_texture") {
			ImageSlotTextureNode* img = (ImageSlotTextureNode*)node;
			if (xml_pending_images) {
				xml_pending_images->push_back({xnode, img->handle});
			}
			else {
				xml_write_image_node(state, xnode, img->handle);
			}
		}
	}

	xml_write_shader_graph_links(shader, xml_root);
}

static void xml_write_image_node(XMLWriteState& state, xml_node xnode, ImageHandle& handle)
{
	{
		{

			bool socket_found = false;

			xml_node xml_node_socket_found;
			xml_attribute attr_name_found;
			xml_attribute attr_name_ui_found;
			xml_attribute attr_value_found;

			for (xml_node xml_node_socket : xnode.children("socket")) {

				xml_attribute attr_name = xml_node_socket.attribute("name");
				xml_attribute attr_name_ui = xml_node_socket.attribute("ui_name");
				xml_attribute attr_value = xml_node_socket.attribute("value");

				//ustring xml_socket_name(attr_name.value());

			if ((attr_name && ustring(attr_name.value()) == "filename") || 
				(attr_name_ui && ustring(attr_name_ui.value()) == "Filename")) {

					xml_node_socket_found = xml_node_socket;
					attr_name_found = attr_name;
					attr_name_ui_found = attr_name_ui;
					attr_value_found = attr_value;

					socket_found = true;
					break;
					//}
				}
			}

			//if (socket_found)
			//	continue;

			//xml_attribute attr_filename = xnode.attribute("filename");
			//if (attr_filename) {
			//	std::string str_filename(attr_filename.value());
			//	if (!str_filename.empty())
			//		continue;
			//}
			//else {
			//	attr_filename = xnode.append_attribute("filename");
			//}

			//xml_node xml_node_socket_found;
			//xml_attribute attr_name_found;
			//xml_attribute attr_name_ui_found;
			//xml_attribute attr_value_found;

			if (!socket_found) {
				xml_node_socket_found = xnode.append_child("socket");
				attr_name_found = xml_node_socket_found.append_attribute("name");
				attr_name_found = "filename";

				attr_name_ui_found = xml_node_socket_found.append_attribute("ui_name");
				attr_name_ui_found = "Filename";

				attr_value_found = xml_node_socket_found.append_attribute("value");
			}

			//ImageMetaData metadata = img->handle.metadata();

			device_image* dt = handle.vdb_image_memory();
			if (dt && dt->host_pointer) {
#if 0
				std::stringstream ss;

				ss << xml_pointer_to_name(dt->host_pointer) << ".exr";
				std::string str = ss.str();
				std::replace(str.begin(), str.end(), ' ', '_');
				string filename(path_join(state.base, str));

				unique_ptr<ImageOutput> image_output(ImageOutput::create(filename));
				if (!image_output) {
					fprintf(stderr, "Failed to create image output for %s\n", filename.c_str());
					return;
				}

				TypeDesc image_type;
				switch (metadata.type) {
				case ImageDataType::IMAGE_DATA_TYPE_FLOAT4:
				case ImageDataType::IMAGE_DATA_TYPE_FLOAT:
					image_type = TypeDesc::FLOAT;
					break;
				case ImageDataType::IMAGE_DATA_TYPE_BYTE4:
				case ImageDataType::IMAGE_DATA_TYPE_BYTE:
					image_type = TypeDesc::UCHAR;
					break;
				case ImageDataType::IMAGE_DATA_TYPE_HALF4:
				case ImageDataType::IMAGE_DATA_TYPE_HALF:
					image_type = TypeDesc::HALF;
					break;
				case ImageDataType::IMAGE_DATA_TYPE_USHORT4:
				case ImageDataType::IMAGE_DATA_TYPE_USHORT:
					image_type = TypeDesc::USHORT;
					break;
				default:
					fprintf(stderr, "Wrong image type");
					return;
				}

				// Setup image specification
				int width = metadata.width;
				int height = metadata.height;
				ImageSpec spec(width, height, metadata.channels, image_type);

				// Use OpenImageIO's ImageBuf for flipping
				ImageBuf img_buf(spec, dt->host_pointer);
				ImageBuf flipped_buf;

				if (!ImageBufAlgo::flip(flipped_buf, img_buf)) {
					fprintf(stderr, "Error flipping the image");
					return;
				}

				if (!image_output->open(filename, spec)) {
					fprintf(stderr, "Failed to open image file for %s\n", filename.c_str());
					return;
				}

				if (!image_output->write_image(image_type, flipped_buf.localpixels())) {
					fprintf(stderr, "Error writing image");
					return;
				}

				// Close the file
				if (!image_output->close()) {
					fprintf(stderr, "Error closing file");
					return;
				}
				attr_filename = filename.c_str();
#endif
				/* Every image once: the nodes that share it (Moana: many) get the same offset. */
				std::string soffset;
				auto written = state.image_offsets.find(dt);
				if (written != state.image_offsets.end()) {
					soffset = written->second;
				}
				else {
					vector<char> output_buffer;
					save_image_to_memory(dt, output_buffer);
					soffset = write_vector_to_binary_file(state, output_buffer);
					state.image_offsets[dt] = soffset;
				}
				attr_value_found = soffset.c_str();

				// MetaData
				xml_node node_attribute = xnode;
				Progress progress;
				ImageMetaData attr = handle.metadata(progress);

				bool is_rgba = (attr.type == IMAGE_DATA_TYPE_FLOAT4 ||
					attr.type == IMAGE_DATA_TYPE_HALF4 ||
					attr.type == IMAGE_DATA_TYPE_BYTE4 ||
					attr.type == IMAGE_DATA_TYPE_USHORT4);

				if (is_rgba)
					attr.channels = 4; //ImageManager::file_load_image

				/* The size of the pixels as stored, which a texture size limit may have scaled
				 * down from the size of the image. */
				attr.width = dt->data_width;
				attr.height = std::max<size_t>(dt->data_height, 1);

				//int channels;			
				ADD_ATTR(channels);

				//size_t width, height, depth;
				ADD_ATTR(width);
				ADD_ATTR(height);
				//ADD_ATTR(depth);
				ADD_ATTR(type);

				///* Optional color space, defaults to raw. */
				//ustring colorspace;
				ADD_ATTR_STR(colorspace);
				//string colorspace_file_hint;
				ADD_ATTR_STR(colorspace_file_hint);
				//const char* colorspace_file_format;
				ADD_ATTR(colorspace_file_format);

				///* Optional transform for 3D images. */
				//bool use_transform_3d;
				//Transform transform_3d;

				///* Automatically set. */
				//bool compress_as_srgb;
			}
		}
	}
}

static void xml_write_shader_graph_links(Shader* shader, xml_node xml_root)
{
	for(ShaderNode * node: shader->graph->nodes) {
		for(ShaderOutput * output: node->outputs) {
			for(ShaderInput * input: output->links) {
				xml_node connect_node = xml_root.append_child("connect");

				xml_attribute attr_from_node = connect_node.append_attribute("from_node");
				attr_from_node = xml_pointer_to_name(output->parent).c_str();

				xml_attribute attr_from_socket = connect_node.append_attribute("from_socket");
				attr_from_socket = output->socket_type.name.c_str();

				xml_attribute attr_from_socket_ui = connect_node.append_attribute("from_socket_ui");
				attr_from_socket_ui = output->socket_type.ui_name.c_str();

				xml_attribute attr_to_node = connect_node.append_attribute("to_node");
				string to_name = xml_pointer_to_name(input->parent);
				if (dynamic_cast<OutputNode*>(input->parent))
					to_name = input->parent->name.string(); // output
				attr_to_node = to_name.c_str();
					
				xml_attribute attr_to_socket = connect_node.append_attribute("to_socket");
				attr_to_socket = input->socket_type.name.c_str();

				xml_attribute attr_to_socket_ui = connect_node.append_attribute("to_socket_ui");
				attr_to_socket_ui = input->socket_type.ui_name.c_str();
			}
		}
	}
	//
	//
	//	xml_write_node(state, shader, graph_node);
	//
	//	ShaderGraph* graph = new ShaderGraph();
	//
	//	/* local state, shader nodes can't link to nodes outside the shader graph */
	//	XMLReader graph_reader;
	//	graph_reader.node_map[ustring("output")] = graph->output();
	//
	//	for (xml_node node = graph_node.first_child(); node; node = node.next_sibling()) {
	//		ustring node_name(node.name());
	//
	//		if (node_name == "connect") {
	//			/* connect nodes */
	//			vector<string> from_tokens, to_tokens;
	//
	//			string_split(from_tokens, node.append_attribute("from").value());
	//			string_split(to_tokens, node.append_attribute("to").value());
	//
	//			if (from_tokens.size() == 2 && to_tokens.size() == 2) {
	//				ustring from_node_name(from_tokens[0]);
	//				ustring from_socket_name(from_tokens[1]);
	//				ustring to_node_name(to_tokens[0]);
	//				ustring to_socket_name(to_tokens[1]);
	//
	//				/* find nodes and sockets */
	//				ShaderOutput* output = NULL;
	//				ShaderInput* input = NULL;
	//
	//				if (graph_reader.node_map.find(from_node_name) != graph_reader.node_map.end()) {
	//					ShaderNode* fromnode = (ShaderNode*)graph_reader.node_map[from_node_name];
	//
	//					foreach(ShaderOutput * out, fromnode->outputs)
	//						if (string_iequals(out->socket_type.name.string(), from_socket_name.string())) {
	//							output = out;
	//						}
	//
	//					if (!output) {
	//						fprintf(stderr,
	//							"Unknown output socket name \"%s\" on \"%s\".\n",
	//							from_node_name.c_str(),
	//							from_socket_name.c_str());
	//					}
	//				}
	//				else {
	//					fprintf(stderr, "Unknown shader node name \"%s\".\n", from_node_name.c_str());
	//				}
	//
	//				if (graph_reader.node_map.find(to_node_name) != graph_reader.node_map.end()) {
	//					ShaderNode* tonode = (ShaderNode*)graph_reader.node_map[to_node_name];
	//
	//					foreach(ShaderInput * in, tonode->inputs)
	//						if (string_iequals(in->socket_type.name.string(), to_socket_name.string())) {
	//							input = in;
	//						}
	//
	//					if (!input) {
	//						fprintf(stderr,
	//							"Unknown input socket name \"%s\" on \"%s\".\n",
	//							to_socket_name.c_str(),
	//							to_node_name.c_str());
	//					}
	//				}
	//				else {
	//					fprintf(stderr, "Unknown shader node name \"%s\".\n", to_node_name.c_str());
	//				}
	//
	//				/* connect */
	//				if (output && input) {
	//					graph->connect(output, input);
	//				}
	//			}
	//			else {
	//				fprintf(stderr, "Invalid from or to value for connect node.\n");
	//			}
	//
	//			continue;
	//		}
	//
	//		ShaderNode* snode = NULL;
	//
	//#ifdef WITH_OSL
	//		if (node_name == "osl_shader") {
	//			ShaderManager* manager = state.scene->shader_manager;
	//
	//			if (manager->use_osl()) {
	//				std::string filepath;
	//
	//				if (scene_write_xml_string(&filepath, node, "src")) {
	//					if (path_is_relative(filepath)) {
	//						filepath = path_join(state.base, filepath);
	//					}
	//
	//					snode = OSLShaderManager::osl_node(graph, manager, filepath, "");
	//
	//					if (!snode) {
	//						fprintf(stderr, "Failed to create OSL node from \"%s\".\n", filepath.c_str());
	//						continue;
	//					}
	//				}
	//				else {
	//					fprintf(stderr, "OSL node missing \"src\" attribute.\n");
	//					continue;
	//				}
	//			}
	//			else {
	//				fprintf(stderr, "OSL node without using --shadingsys osl.\n");
	//				continue;
	//			}
	//		}
	//		else
	//#endif
	//		{
	//			/* exception for name collision */
	//			if (node_name == "background") {
	//				node_name = "background_shader";
	//			}
	//
	//			const NodeType* node_type = NodeType::find(node_name);
	//
	//			if (!node_type) {
	//				fprintf(stderr, "Unknown shader node \"%s\".\n", node.name());
	//				continue;
	//			}
	//			else if (node_type->type != NodeType::SHADER) {
	//				fprintf(stderr, "Node type \"%s\" is not a shader node.\n", node_type->name.c_str());
	//				continue;
	//			}
	//			else if (node_type->create == NULL) {
	//				fprintf(stderr, "Can't create abstract node type \"%s\".\n", node_type->name.c_str());
	//				continue;
	//			}
	//
	//			snode = (ShaderNode*)node_type->create(node_type);
	//			snode->set_owner(graph);
	//		}
	//
	//		xml_write_node(graph_reader, snode, node);
	//
	//		if (node_name == "image_texture") {
	//			ImageTextureNode* img = (ImageTextureNode*)snode;
	//			ustring filename(path_join(state.base, img->get_filename().string()));
	//			img->set_filename(filename);
	//		}
	//		else if (node_name == "environment_texture") {
	//			EnvironmentTextureNode* env = (EnvironmentTextureNode*)snode;
	//			ustring filename(path_join(state.base, env->get_filename().string()));
	//			env->set_filename(filename);
	//		}
	//
	//		if (snode) {
	//			/* add to graph */
	//			graph->add(snode);
	//		}
	//	}
	//
	//	shader->set_graph(graph);
	//	shader->tag_update(state.scene);
}

//void scene_write_xml_shader(XMLWriteState& state, xml_node node)
//{
//	//Shader* shader = new Shader();
//	for(Shader * shader: state.scene->shaders) {
//
//		//if (shader->name == "default_background" ||
//		//	shader->name == "default_empty" ||
//		//	shader->name == "default_light" ||
//		//	shader->name == "default_surface" ||
//		//	shader->name == "default_volume")
//		//	continue;
//
//		//xml_node xml_shader = node.append_child(shader->type->name.c_str());
//		xml_node xml_shader = xml_write_node(state, shader, node);
//
//		//if (shader->name == "default_background" ||
//		//	shader->name == "default_empty" ||
//		//	shader->name == "default_light" ||
//		//	shader->name == "default_surface" ||
//		//	shader->name == "default_volume") {
//
//		//	xml_attribute name_attr = xml_shader.attribute("name");
//		//	name_attr = shader->name.c_str();
//		//}
//
//		scene_write_xml_shader_graph(state, shader, xml_shader);
//	}
//	//state.scene->shaders.push_back(shader);
//}

/* Background */

//void scene_write_xml_background(Scene* scene, xml_node node)
//{
//	/* Background Settings */
//	xml_write_node(scene->background, node);
//
//	/* Background Shader */
//	Shader* shader = scene->default_background;
//	xml_node xml_shader = node.append_child(shader->type->name.c_str());
//	xml_write_node(shader, xml_shader);
//
//	scene_write_xml_shader_graph(shader, node);
//}

/* Mesh */

//Mesh* xml_add_mesh(Scene* scene, const Transform& tfm, Object* object)
//{
//    if (object && object->get_geometry()->is_mesh()) {
//        /* Use existing object and mesh */
//        object->set_tfm(tfm);
//        Geometry* geometry = object->get_geometry();
//        return static_cast<Mesh*>(geometry);
//    }
//    else {
//        /* Create mesh */
//        Mesh* mesh = new Mesh();
//        scene->geometry.push_back(mesh);
//
//        /* Create object. */
//        Object* object = new Object();
//        object->set_geometry(mesh);
//        object->set_tfm(tfm);
//        scene->objects.push_back(object);
//
//        return mesh;
//    }
//}
//

void scene_write_xml_geom(XMLWriteState& state, xml_node node)
{
	for(Geometry * geom: state.scene->geometry) {
		//xml_node xml_node = node.append_child(mesh->type->name.c_str());
		xml_node xml_node_geom = xml_write_node(state, geom, node);

		//Type geometry_type;
		xml_attribute attr_gt = xml_node_geom.append_attribute("geometry_type");
		attr_gt = geom->geometry_type;

		/* No socket: ribbons by default, the ANARI device uses thick linear curves. */
		if (geom->is_hair()) {
			xml_node_geom.append_attribute("curve_shape") = int(static_cast<Hair*>(geom)->curve_shape);
		}

		/* The object transform was applied to the vertices (ObjectManager::apply_static_transforms):
		 * the objects are written with an identity transform, and a negative scale has to be
		 * known to flip the normals of the mirrored geometry (black surfaces without it). */
		if (geom->transform_applied) {
			xml_node_geom.append_attribute("transform_applied") = true;
			xml_node_geom.append_attribute("transform_negative_scaled") =
			    geom->transform_negative_scaled;
		}

		if (geom->attributes.attributes.size() > 0) {
			//AttributeSet attributes;
			//xml_node node_attributes = xml_node_geom.append_child("attributes");
			for(Attribute & attr: geom->attributes.attributes) {
				xml_node node_attribute = xml_node_geom.append_child("attribute");

				//ustring name;
				//ADD_ATTR_STR(name);
				xml_attribute attr_name = node_attribute.append_attribute("name");
				attr_name = attr.name.string().c_str();//(xml_pointer_to_name(&attr) + "_" + attr.name.string()).c_str();

				//AttributeStandard std;
				ADD_ATTR_ENUM(std);				

				//TypeDesc type;
				ADD_ATTR_TYPE_DESC(type);
				//ADD_ATTR_DTYPE(attr.type, basetype);      ///< C data type at the heart of our type
				//ADD_ATTR_DTYPE(attr.type, aggregate);     ///< What kind of AGGREGATE is it?
				//ADD_ATTR_DTYPE(attr.type, vecsemantics);  ///< Hint: What does the aggregate represent?
				//ADD_ATTR_DTYPE(attr.type, reserved);      ///< Reserved for future expansion
				//ADD_ATTR_DTYPE(attr.type, arraylen);      ///< Array length, 0 = not array, -1 = unsized

				//AttributeElement element;
				ADD_ATTR_ENUM(element);

				//uint flags;
				ADD_ATTR(flags);

				/* Element count: positions define it for the geometry, so the reader needs it. */
				ADD_ATTR(size);

				//vector<char> buffer;
				xml_attribute attr_buffer = node_attribute.append_attribute("buffer");

				std::string str_buffer = xml_pointer_to_name(&attr) + "_" + attr.name.string();

				std::stringstream ss;								

				if (attr.element == AttributeElement::ATTR_ELEMENT_VOXEL) {
					ImageHandle handle = attr.data_voxel();
					VDBImageLoader *vdb_loader = handle.vdb_loader();

					//vector<char> buffer;
					//// Convert the stringstream to a vector<char>			
					//std::ostringstream stream(std::ios_base::binary);
					//openvdb::io::Stream(stream).write({ vdb_loader->get_grid() });
					//stream.flush();
					//const std::string& str = stream.str();
					//buffer.assign(str.begin(), str.end());

					//ss << write_vector_to_binary_file(state, geom, string("buffer"), buffer);

					//std::stringstream ss;
					//ss << geom->type->name << "_" << geom->name << "_" << attr.name.string() + string("_") + string("buffer") << ".vdb";					
					//ss << attr_name.value() << ".vdb";					
					//std::replace(str.begin(), str.end(), ' ', '_');
					//ss << str_buffer << ".vdb";
					//string filename(path_join(state.base, ss.str()));
					//openvdb::io::File(filename).write({ vdb_loader->get_grid() });
					
#ifdef WITH_OPENVDB  
					// Convert the stringstream to a vector<char>
					vector<char> file_content;
					std::ostringstream stream(std::ios_base::binary);
					openvdb::io::Stream(stream).write({ vdb_loader->get_grid() });
					stream.flush();
					const std::string& str = stream.str();
					file_content.assign(str.begin(), str.end());
					ss << write_vector_to_binary_file(state, file_content);

					xml_attribute attr_volume_type = node_attribute.append_attribute("volume_type");
					attr_volume_type = "openvdb";
#endif				
				}
				else {
					/* All motion steps in one buffer, the center step first. */
					const size_t step_bytes = size_t(attr.size) * attr.data_sizeof();
					vector<char> buffer(step_bytes * attr.num_motion_steps());
					for (int step = 0; step < attr.num_motion_steps(); step++) {
						if (step_bytes && attr.data(step)) {
							memcpy(buffer.data() + step * step_bytes, attr.data(step), step_bytes);
						}
					}
					ss << write_vector_to_binary_file(state, buffer);
				}

				attr_buffer = ss.str().c_str();
			}
		}

		//BoundBox bounds;
		//Transform transform_normal;
		xml_flush(state, node);
	}

//    /* add mesh */
//    Mesh* mesh = xml_add_mesh(state.scene, state.tfm, state.object);
//    array<Node*> used_shaders = mesh->get_used_shaders();
//    used_shaders.push_back_slow(state.shader);
//    mesh->set_used_shaders(used_shaders);
//
//    /* read state */
//    int shader = 0;
//    bool smooth = state.smooth;
//
//    /* read vertices and polygons */
//    vector<float3> P;
//    vector<float3> VN; /* Vertex normals */
//    vector<float> UV;
//    vector<float> T;  /* UV tangents */
//    vector<float> TS; /* UV tangent signs */
//    vector<int> verts, nverts;
//
//    scene_write_xml_float3_array(P, node, "P");
//    scene_write_xml_int_array(verts, node, "verts");
//    scene_write_xml_int_array(nverts, node, "nverts");
//
//    if (scene_write_xml_equal_string(node, "subdivision", "catmull-clark")) {
//        mesh->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
//    }
//    else if (scene_write_xml_equal_string(node, "subdivision", "linear")) {
//        mesh->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
//    }
//
//    array<float3> P_array;
//    P_array = P;
//
//    if (mesh->get_subdivision_type() == Mesh::SUBDIVISION_NONE) {
//        /* create vertices */
//
//        mesh->set_verts(P_array);
//
//        size_t num_triangles = 0;
//        for (size_t i = 0; i < nverts.size(); i++) {
//            num_triangles += nverts[i] - 2;
//        }
//        mesh->reserve_mesh(mesh->get_verts().size(), num_triangles);
//
//        /* create triangles */
//        int index_offset = 0;
//
//        for (size_t i = 0; i < nverts.size(); i++) {
//            for (int j = 0; j < nverts[i] - 2; j++) {
//                int v0 = verts[index_offset];
//                int v1 = verts[index_offset + j + 1];
//                int v2 = verts[index_offset + j + 2];
//
//                assert(v0 < (int)P.size());
//                assert(v1 < (int)P.size());
//                assert(v2 < (int)P.size());
//
//                mesh->add_triangle(v0, v1, v2, shader, smooth);
//            }
//
//            index_offset += nverts[i];
//        }
//
//        /* Vertex normals */
//        if (scene_write_xml_float3_array(VN, node, Attribute::standard_name(ATTR_STD_VERTEX_NORMAL))) {
//            Attribute* attr = mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);
//            float3* fdata = attr->data_float3();
//
//            /* Loop over the normals */
//            for (auto n : VN) {
//                fdata[0] = n;
//                fdata++;
//            }
//        }
//
//        /* UV map */
//        if (scene_write_xml_float_array(UV, node, "UV") ||
//            scene_write_xml_float_array(UV, node, Attribute::standard_name(ATTR_STD_UV)))
//        {
//            Attribute* attr = mesh->attributes.add(ATTR_STD_UV);
//            float2* fdata = attr->data_float2();
//
//            /* Loop over the triangles */
//            index_offset = 0;
//            for (size_t i = 0; i < nverts.size(); i++) {
//                for (int j = 0; j < nverts[i] - 2; j++) {
//                    int v0 = index_offset;
//                    int v1 = index_offset + j + 1;
//                    int v2 = index_offset + j + 2;
//
//                    assert(v0 * 2 + 1 < (int)UV.size());
//                    assert(v1 * 2 + 1 < (int)UV.size());
//                    assert(v2 * 2 + 1 < (int)UV.size());
//
//                    fdata[0] = make_float2(UV[v0 * 2], UV[v0 * 2 + 1]);
//                    fdata[1] = make_float2(UV[v1 * 2], UV[v1 * 2 + 1]);
//                    fdata[2] = make_float2(UV[v2 * 2], UV[v2 * 2 + 1]);
//                    fdata += 3;
//                }
//
//                index_offset += nverts[i];
//            }
//        }
//
//        /* Tangents */
//        if (scene_write_xml_float_array(T, node, Attribute::standard_name(ATTR_STD_UV_TANGENT))) {
//            Attribute* attr = mesh->attributes.add(ATTR_STD_UV_TANGENT);
//            float3* fdata = attr->data_float3();
//
//            /* Loop over the triangles */
//            index_offset = 0;
//            for (size_t i = 0; i < nverts.size(); i++) {
//                for (int j = 0; j < nverts[i] - 2; j++) {
//                    int v0 = index_offset;
//                    int v1 = index_offset + j + 1;
//                    int v2 = index_offset + j + 2;
//
//                    assert(v0 * 3 + 2 < (int)T.size());
//                    assert(v1 * 3 + 2 < (int)T.size());
//                    assert(v2 * 3 + 2 < (int)T.size());
//
//                    fdata[0] = make_float3(T[v0 * 3], T[v0 * 3 + 1], T[v0 * 3 + 2]);
//                    fdata[1] = make_float3(T[v1 * 3], T[v1 * 3 + 1], T[v1 * 3 + 2]);
//                    fdata[2] = make_float3(T[v2 * 3], T[v2 * 3 + 1], T[v2 * 3 + 2]);
//                    fdata += 3;
//                }
//                index_offset += nverts[i];
//            }
//        }
//
//        /* Tangent signs */
//        if (scene_write_xml_float_array(TS, node, Attribute::standard_name(ATTR_STD_UV_TANGENT_SIGN))) {
//            Attribute* attr = mesh->attributes.add(ATTR_STD_UV_TANGENT_SIGN);
//            float* fdata = attr->data_float();
//
//            /* Loop over the triangles */
//            index_offset = 0;
//            for (size_t i = 0; i < nverts.size(); i++) {
//                for (int j = 0; j < nverts[i] - 2; j++) {
//                    int v0 = index_offset;
//                    int v1 = index_offset + j + 1;
//                    int v2 = index_offset + j + 2;
//
//                    assert(v0 < (int)TS.size());
//                    assert(v1 < (int)TS.size());
//                    assert(v2 < (int)TS.size());
//
//                    fdata[0] = TS[v0];
//                    fdata[1] = TS[v1];
//                    fdata[2] = TS[v2];
//                    fdata += 3;
//                }
//                index_offset += nverts[i];
//            }
//        }
//    }
//    else {
//        /* create vertices */
//        mesh->set_verts(P_array);
//
//        size_t num_ngons = 0;
//        size_t num_corners = 0;
//        for (size_t i = 0; i < nverts.size(); i++) {
//            num_ngons += (nverts[i] == 4) ? 0 : 1;
//            num_corners += nverts[i];
//        }
//        mesh->reserve_subd_faces(nverts.size(), num_ngons, num_corners);
//
//        /* create subd_faces */
//        int index_offset = 0;
//
//        for (size_t i = 0; i < nverts.size(); i++) {
//            mesh->add_subd_face(&verts[index_offset], nverts[i], shader, smooth);
//            index_offset += nverts[i];
//        }
//
//        /* UV map */
//        if (scene_write_xml_float_array(UV, node, "UV") ||
//            scene_write_xml_float_array(UV, node, Attribute::standard_name(ATTR_STD_UV)))
//        {
//            Attribute* attr = mesh->subd_attributes.add(ATTR_STD_UV);
//            float3* fdata = attr->data_float3();
//
//#if 0
//            if (subdivide_uvs) {
//                attr->flags |= ATTR_SUBDIVIDED;
//            }
//#endif
//
//            index_offset = 0;
//            for (size_t i = 0; i < nverts.size(); i++) {
//                for (int j = 0; j < nverts[i]; j++) {
//                    *(fdata++) = make_float3(UV[index_offset++]);
//                }
//            }
//        }
//
//        /* setup subd params */
//        float dicing_rate = state.dicing_rate;
//        scene_write_xml_float(&dicing_rate, node, "dicing_rate");
//        dicing_rate = std::max(0.1f, dicing_rate);
//
//        mesh->set_subd_dicing_rate(dicing_rate);
//        mesh->set_subd_objecttoworld(state.tfm);
//    }
//
//    /* we don't yet support arbitrary attributes, for now add vertex
//     * coordinates as generated coordinates if requested */
//    if (mesh->need_attribute(state.scene, ATTR_STD_GENERATED)) {
//        Attribute* attr = mesh->attributes.add(ATTR_STD_GENERATED);
//        memcpy(
//            attr->data_float3(), mesh->get_verts().data(), sizeof(float3) * mesh->get_verts().size());
//    }
}

/* Light */

//void scene_write_xml_light(XMLWriteState& state, xml_node node)
//{
//	//Light* light = new Light();
//
//	//light->set_shader(state.shader);
//	for(Light *light: state.scene->lights) {
//		//xml_node xml_node = node.append_child(light->type->name.c_str());
//		//if (light->get_light_type() != LIGHT_BACKGROUND)
//		xml_write_node(state, light, node);
//	}
//
//	//state.scene->lights.push_back(light);
//}

//void scene_write_xml_particle_systems(XMLWriteState& state, xml_node node)
//{
//	for(ParticleSystem * ps: state.scene->particle_systems) {
//		xml_write_node(state, ps, node);
//	}
//}

//void scene_write_xml_passes(XMLWriteState& state, xml_node node)
//{
//	foreach(Pass * pass, scene->passes) {
//		xml_write_node(pass, node);
//	}
//}
//
//void scene_write_xml_procedurals(XMLWriteState& state, xml_node node)
//{
//	foreach(Procedural * p, scene->procedurals) {
//		xml_write_node(p, node);
//	}
//}

/* Transform */

//void scene_write_xml_transform(xml_node node, Transform& tfm)
//{
//    if (node.append_attribute("matrix")) {
//        vector<float> matrix;
//        if (scene_write_xml_float_array(matrix, node, "matrix") && matrix.size() == 16) {
//            ProjectionTransform projection = *(ProjectionTransform*)&matrix[0];
//            tfm = tfm * projection_to_transform(projection_transpose(projection));
//        }
//    }
//
//    if (node.append_attribute("translate")) {
//        float3 translate = zero_float3();
//        scene_write_xml_float3(&translate, node, "translate");
//        tfm = tfm * transform_translate(translate);
//    }
//
//    if (node.append_attribute("rotate")) {
//        float4 rotate = zero_float4();
//        scene_write_xml_float4(&rotate, node, "rotate");
//        tfm = tfm * transform_rotate(DEG2RADF(rotate.x), make_float3(rotate.y, rotate.z, rotate.w));
//    }
//
//    if (node.append_attribute("scale")) {
//        float3 scale = zero_float3();
//        scene_write_xml_float3(&scale, node, "scale");
//        tfm = tfm * transform_scale(scale);
//    }
//}

/* State */

//void scene_write_xml_state(XMLReadState& state, xml_node node)
//{
//	/* Read shader */
//	string shadername;
//
//	if (scene_write_xml_string(&shadername, node, "shader")) {
//		bool found = false;
//
//		foreach(Shader * shader, state.scene->shaders) {
//			if (shader->name == shadername) {
//				state.shader = shader;
//				found = true;
//				break;
//			}
//		}
//
//		if (!found) {
//			fprintf(stderr, "Unknown shader \"%s\".\n", shadername.c_str());
//		}
//	}
//
//	/* Read object */
//	string objectname;
//
//	if (scene_write_xml_string(&objectname, node, "object")) {
//		bool found = false;
//
//		foreach(Object * object, state.scene->objects) {
//			if (object->name == objectname) {
//				state.object = object;
//				found = true;
//				break;
//			}
//		}
//
//		if (!found) {
//			fprintf(stderr, "Unknown object \"%s\".\n", objectname.c_str());
//		}
//	}
//
//	scene_write_xml_float(&state.dicing_rate, node, "dicing_rate");
//
//	/* read smooth/flat */
//	if (scene_write_xml_equal_string(node, "interpolation", "smooth")) {
//		state.smooth = true;
//	}
//	else if (scene_write_xml_equal_string(node, "interpolation", "flat")) {
//		state.smooth = false;
//	}
//}

/* Object */

/* Compact objects. Most objects of a large scene are instances that differ from each other
 * only in their transform and a few per-instance values. Such objects are written as
 *   <object_prototype index="k" ...sockets.../>   once per distinct set of the other sockets,
 *   <object_table count="N" record_size="96" data="offset"/>   one record per object in .bin,
 * instead of one <object> element each (Moana: 36M elements, hundreds of GB as a DOM).
 * Objects with array sockets (motion) or attributes are written as full <object> elements. */

struct XMLObjectRecord {
	int32_t prototype;
	uint32_t random_id;
	int32_t pass_id;
	float alpha;
	float color[3];
	float dupli_generated[3];
	float dupli_uv[2];
	float tfm[12]; /* Row major 3x4, identity when the transform is applied to the geometry. */
};
static_assert(sizeof(XMLObjectRecord) == 96, "XMLObjectRecord layout");

static bool xml_object_instance_socket(const SocketType& socket)
{
	static const ustring names[] = {ustring("tfm"), ustring("random_id"), ustring("pass_id"),
	                                ustring("alpha"), ustring("color"),
	                                ustring("dupli_generated"), ustring("dupli_uv"),
	                                ustring("asset_name")};
	for (const ustring& name : names) {
		if (socket.name == name) {
			return true;
		}
	}
	return false;
}

/* The key of the sockets that are not per-instance, or false when the object needs a full
 * <object> element. */
static bool xml_object_key(Object* ob, string& key)
{
	std::ostringstream ss;
	/* The layout of the object attributes; their values go to the attribute blob. */
	for (const ParamValue& pv : ob->attributes) {
		ss << pv.name().string() << ':' << typedesc_to_cstr(pv.type()) << ':' << pv.nvalues() << ':'
		   << int(pv.interp()) << ':' << pv.datasize() << ';';
	}
	ss << '|';
	for (const SocketType& socket : ob->type->inputs) {
		if (socket.type == SocketType::CLOSURE || socket.type == SocketType::UNDEFINED ||
		    (socket.flags & SocketType::INTERNAL) || xml_object_instance_socket(socket)) {
			continue;
		}
		if (socket.default_value && ob->has_default_value(socket)) {
			continue;
		}
		ss << socket.name.string() << '=';
		switch (socket.type) {
		case SocketType::BOOLEAN: ss << ob->get_bool(socket); break;
		case SocketType::INT: ss << ob->get_int(socket); break;
		case SocketType::UINT: ss << ob->get_uint(socket); break;
		case SocketType::UINT64: ss << ob->get_uint64(socket); break;
		case SocketType::FLOAT: {
			const float f = ob->get_float(socket);
			uint32_t bits;
			memcpy(&bits, &f, sizeof(bits));
			ss << bits;
			break;
		}
		case SocketType::ENUM:
		case SocketType::STRING: ss << ob->get_string(socket); break;
		case SocketType::NODE: ss << (const void*)ob->get_node(socket); break;
		default:
			return false;
		}
		ss << ';';
	}
	key = ss.str();
	return true;
}

static void xml_object_record(Object* ob, int prototype, XMLObjectRecord& r)
{
	r.prototype = prototype;
	r.random_id = ob->get_random_id();
	r.pass_id = ob->get_pass_id();
	r.alpha = ob->get_alpha();
	const float3 c = ob->get_color();
	r.color[0] = c.x; r.color[1] = c.y; r.color[2] = c.z;
	const float3 g = ob->get_dupli_generated();
	r.dupli_generated[0] = g.x; r.dupli_generated[1] = g.y; r.dupli_generated[2] = g.z;
	const float2 uv = ob->get_dupli_uv();
	r.dupli_uv[0] = uv.x; r.dupli_uv[1] = uv.y;
	/* The transform of the object also when it was applied to the geometry, which is marked
	 * transform_applied for the reader: the kernel takes the negative scale flag of the object
	 * (SD_OBJECT_NEGATIVE_SCALE, flipped normals of mirrored geometry) from it. */
	const Transform tfm = ob->get_tfm();
	for (int i = 0; i < 3; i++) {
		r.tfm[i * 4 + 0] = tfm[i][0];
		r.tfm[i * 4 + 1] = tfm[i][1];
		r.tfm[i * 4 + 2] = tfm[i][2];
		r.tfm[i * 4 + 3] = tfm[i][3];
	}
}

static void scene_write_xml_object_full(XMLWriteState& state, Object* object, xml_node node);

void scene_write_xml_object(XMLWriteState& state, xml_node node)
{
	std::unordered_map<string, int> prototypes;
	vector<XMLObjectRecord> records;
	records.reserve(state.scene->objects.size());
	/* The values of the object attributes of all table objects, in object order; the layout
	 * is the <attribute> list of the prototype. */
	vector<char> attr_values;
	size_t num_full = 0;

	for (Object* object : state.scene->objects) {
		string key;
		if (!xml_object_key(object, key)) {
			scene_write_xml_object_full(state, object, node);
			num_full++;
			xml_flush(state, node);
			continue;
		}
		auto it = prototypes.find(key);
		if (it == prototypes.end()) {
			const int index = int(prototypes.size());
			it = prototypes.emplace(key, index).first;
			xml_node xml_proto = xml_write_node(state, object, node);
			xml_proto.set_name("object_prototype");
			xml_proto.append_attribute("index") = index;
			for (const ParamValue& pv : object->attributes) {
				xml_node node_attribute = xml_proto.append_child("attribute");
				node_attribute.append_attribute("name") = pv.name().c_str();
				node_attribute.append_attribute("type") = typedesc_to_cstr(pv.type());
				node_attribute.append_attribute("nvalues") = pv.nvalues();
				node_attribute.append_attribute("interp") = enum_to_str(pv.interp());
				node_attribute.append_attribute("size") = std::to_string(pv.datasize()).c_str();
			}
			xml_flush(state, node);
		}
		XMLObjectRecord r;
		xml_object_record(object, it->second, r);
		records.push_back(r);
		for (const ParamValue& pv : object->attributes) {
			const char* p = reinterpret_cast<const char*>(pv.data());
			attr_values.insert(attr_values.end(), p, p + pv.datasize());
		}
	}

	if (!records.empty()) {
		vector<char> data(records.size() * sizeof(XMLObjectRecord));
		memcpy(data.data(), records.data(), data.size());
		vector<XMLObjectRecord>().swap(records);
		const size_t count = data.size() / sizeof(XMLObjectRecord);
		xml_node table = node.append_child("object_table");
		table.append_attribute("count") = std::to_string(count).c_str();
		table.append_attribute("record_size") = std::to_string(sizeof(XMLObjectRecord)).c_str();
		table.append_attribute("data") = write_vector_to_binary_file(state, data).c_str();
		if (!attr_values.empty()) {
			table.append_attribute("attr_data") =
			    write_vector_to_binary_file(state, attr_values).c_str();
		}
		xml_flush(state, node, true);
		fprintf(stderr,
		        "XML export: %zu objects in a table with %zu prototypes (%zu bytes of attributes), "
		        "%zu full objects.\n",
		        count, prototypes.size(), attr_values.size(), num_full);
	}
}

static void scene_write_xml_object_full(XMLWriteState& state, Object* object, xml_node node)
{
	{
		xml_node xml_node_obj = xml_write_node(state, object, node);
		/* xml_write_node() leaves the transform out when it was applied to the geometry, see
		 * xml_object_record(). */
		if (!xml_node_obj.find_child_by_attribute("socket", "name", "tfm")) {
			xml_node socket = xml_node_obj.append_child("socket");
			socket.append_attribute("name") = "tfm";
			socket.append_attribute("ui_name") = "Transform";
			socket.append_attribute("value") = "";
			socket.append_attribute("type_name") = "transform";
		}
		xml_write_full_precision_transform(xml_node_obj, "tfm", object->get_tfm());

		if (object->attributes.size() > 0) {
			//AttributeSet attributes;
			//xml_node node_attributes = xml_node_obj.append_child("attributes");
			for(ParamValue & param_value: object->attributes) {
				xml_node node_attribute = xml_node_obj.append_child("attribute");

				//ustring m_name;   ///< data name
				xml_attribute attr_name = node_attribute.append_attribute("name");
				attr_name = (xml_pointer_to_name(&param_value) + "_" + param_value.name().string()).c_str();

				//TypeDesc m_type;  ///< data type, which may itself be an array
				//xml_attribute attr_type = node_attribute.append_attribute("type");
				//attr_type = (int)param_value.type();// .c_str();

				//ADD_ATTR(type);
				ADD_ATTR_DTYPE_DESC(param_value.type(), type);
				//ADD_ATTR_DTYPE(param_value.type(), basetype);      ///< C data type at the heart of our type
				//ADD_ATTR_DTYPE(param_value.type(), aggregate);     ///< What kind of AGGREGATE is it?
				//ADD_ATTR_DTYPE(param_value.type(), vecsemantics);  ///< Hint: What does the aggregate represent?
				//ADD_ATTR_DTYPE(param_value.type(), reserved);      ///< Reserved for future expansion
				//ADD_ATTR_DTYPE(param_value.type(), arraylen);      ///< Array length, 0 = not array, -1 = unsized

				//union {
				//	char localval[16];
				//	const void* ptr;
				//} m_data;  ///< Our data, either a pointer or small local value

				vector<char> data(param_value.datasize());
				memcpy(data.data(), param_value.data(), param_value.datasize());
				xml_attribute attr_data = node_attribute.append_attribute("data");
				std::stringstream ss;
				ss << write_vector_to_binary_file(state, data);
				attr_data = ss.str().c_str();

				//int m_nvalues = 0;  ///< number of values of the given type
				//unsigned char m_interp = INTERP_CONSTANT;  ///< Interpolation type
				xml_attribute attr_interp = node_attribute.append_attribute("interp");
				attr_interp = enum_to_str(param_value.interp());
				//bool m_copy = false;
				//bool m_nonlocal = false;
				//xml_attribute attr_nonlocal = node_attribute.append_attribute("nonlocal");
				//attr_nonlocal = param_value.is_nonlocal();
			}
		}
	}
}

/* Scene */

static void scene_write_xml_shaders(XMLWriteState& state, xml_node scene_node)
{
	for (Shader* shader : state.scene->shaders) {
		xml_node xml_shader = xml_write_node(state, shader, scene_node);
		scene_write_xml_shader_graph(state, shader, xml_shader);
	}
}

/* xml_write_node() prints transforms with 6 significant digits, millimetres at the scale of
 * Moana's island; the camera gets its matrix with full float precision. */
static void xml_write_full_precision_transform(xml_node xnode, const char* socket_name,
                                               const Transform& tfm)
{
	for (xml_node socket : xnode.children("socket")) {
		if (string_iequals(socket.attribute("name").value(), socket_name)) {
			string value;
			for (int i = 0; i < 3; i++) {
				for (int j = 0; j < 4; j++) {
					value += string_printf((i || j) ? " %.9g" : "%.9g", (double)tfm[i][j]);
				}
			}
			socket.attribute("value") = value.c_str();
		}
	}
}

/* Everything but the shaders. */
void scene_write_xml_scene(XMLWriteState& state, xml_node scene_node)
{
	//Camera* camera;
	xml_node xml_camera = xml_write_node(state, state.scene->camera, scene_node);
	xml_camera.attribute("name") = "camera";
	xml_write_full_precision_transform(xml_camera, "matrix", state.scene->camera->get_matrix());
	//Camera* dicing_camera;
	xml_write_node(state, state.scene->dicing_camera, scene_node).attribute("name") = "dicing_camera";
	//Film* film;
	xml_write_node(state, state.scene->film, scene_node).attribute("name") = "film";
	//Background* background;
	xml_write_node(state, state.scene->background, scene_node).attribute("name") = "background";
	//Integrator* integrator;
	xml_write_node(state, state.scene->integrator, scene_node).attribute("name") = "integrator";

#if 0
	///* data lists */
	//unique_ptr_vector<Background> backgrounds;
	for (Background* b : state.scene->backgrounds) {
		xml_write_node(state, b, scene_node);
	}
	//unique_ptr_vector<Film> films;
	for (Film* f : state.scene->films) {
		xml_write_node(state, f, scene_node);
	}	 
	//unique_ptr_vector<Integrator> integrators;
	for (Integrator* i : state.scene->integrators) {
		xml_write_node(state, i, scene_node);
	}
	//unique_ptr_vector<Camera> cameras;
	for (Camera* c : state.scene->cameras) {
		xml_write_node(state, c, scene_node);
	}

	//unique_ptr_vector<Pass> passes;
	for (Pass* p : state.scene->passes) {
		xml_write_node(state, p, scene_node);
	}
	//unique_ptr_vector<ParticleSystem> particle_systems;
	for (ParticleSystem* ps : state.scene->particle_systems) {
		xml_write_node(state, ps, scene_node);
	}
#endif
	//unique_ptr_vector<Geometry> geometry;
	scene_write_xml_geom(state, scene_node);

#if 0
	//unique_ptr_vector<Procedural> procedurals;
	for (Procedural* p : state.scene->procedurals) {
		xml_write_node(state, p, scene_node);
	}
#endif

	//unique_ptr_vector<Object> objects;
	scene_write_xml_object(state, scene_node);

//	//for (xml_node node = scene_node.first_child(); node; node = node.next_sibling()) {
//		//if (string_iequals(node.name(), "film")) {
//	//xml_node film = scene_node.append_child(scene->film->type->name.c_str());
//	xml_write_node(state, state.scene->film, scene_node).attribute("name") = "film";
//	//}
////	else if (string_iequals(node.name(), "integrator")) {
//	//xml_node integrator = scene_node.append_child("integrator");
//	xml_write_node(state, state.scene->integrator, scene_node).attribute("name") = "integrator";
//	//}
//	//else if (string_iequals(node.name(), "camera")) {
//	//xml_node camera = scene_node.append_child("camera");
//	xml_write_node(state, state.scene->camera, scene_node).attribute("name") = "camera";
//	//}
//	//		else if (string_iequals(node.name(), "background")) {
//	//xml_node background = scene_node.append_child("background");
//	//scene_write_xml_background(scene, background);
//	xml_write_node(state, state.scene->background, scene_node).attribute("name") = "background";
	//		}
	//		else if (string_iequals(node.name(), "shader")) {
	//xml_node shader = scene_node.append_child("shader");
	//scene_write_xml_shader(state, scene_node);
	//		}
	//		else if (string_iequals(node.name(), "light")) {	
	//scene_write_xml_light(state, scene_node);
	//		}
	//		else if (string_iequals(node.name(), "mesh")) {
	//xml_node mesh = scene_node.append_child("mesh");
	//scene_write_xml_geom(state, scene_node);

	//scene_write_xml_particle_systems(state, scene_node);
	//scene_write_xml_passes(scene, scene_node);
	//scene_write_xml_procedurals(scene, scene_node);

	//		}
	//		else if (string_iequals(node.name(), "transform")) {
	//			XMLReadState substate = state;
	//
	   //         xml_node transform = scene_node.append_child("transform");
				//scene_write_xml_transform(transform, scene/*substate.tfm*/);
				//scene_write_xml_scene(scene, transform);
	//		}
	//		else if (string_iequals(node.name(), "state")) {
	//			XMLReadState substate = state;
	//
	   //         xml_node state = scene_node.append_child("state");
				//scene_write_xml_state(scene, state);
				//scene_write_xml_scene(scene, state);
	//		}
	//		else if (string_iequals(node.name(), "include")) {
	//			string src;
				//xml_node node_include = scene_node.append_child("include");

	//			if (scene_write_xml_string(&src, node, "src")) {
	//				scene_write_xml_include(state, src);
	//			}
	//		}
	//		else if (string_iequals(node.name(), "object")) {
	//			XMLReadState substate = state;
	//
	   //         xml_node object = scene_node.append_child("object");
	//scene_write_xml_object(state, scene_node);
				//scene_write_xml_scene(scene, object);
	//		}
	//#ifdef WITH_ALEMBIC
	//		else if (string_iequals(node.name(), "alembic")) {
	//			scene_write_xml_alembic(state, node);
	//		}
	//#endif
	//		else {
	//			fprintf(stderr, "Unknown node \"%s\".\n", node.name());
	//		}
		//}
}

/* File */

/* The export runs in two steps around Scene::device_update():
 *
 *   scene_write_xml_begin()  before the shaders are compiled: opens the files and writes the
 *                            shader graphs as the application built them. ShaderGraph::finalize()
 *                            rewrites a graph in place (constant folding, the bump nodes of
 *                            refine_bump_nodes() and bump_from_displacement(), whose flags are
 *                            no sockets, the weights of transform_multi_closure()), so a graph
 *                            written after it does not render the same when it is finalized
 *                            again by the reader.
 *   scene_write_xml_file()   after the update: the pixels of the images of those graphs (now
 *                            loaded), then camera, film, background, integrator, geometry and
 *                            objects.
 *
 * scene_write_xml_file() without scene_write_xml_begin() writes everything at once, the shader
 * graphs as they are then. */

struct XMLWriteSession {
	Scene* scene = nullptr;
	string filepath;
	XMLWriteState state;
	std::ofstream xml_file;
	xml_document doc;
	xml_node cycles;
	vector<XMLPendingImage> images;
};
static XMLWriteSession* xml_session = nullptr;

static bool xml_open(XMLWriteSession& session, const string& filename_xml)
{
	const string filename_bin = filename_xml + string(".bin");
	session.state.file.open(filename_bin, std::ios::binary);
	if (!session.state.file.is_open()) {
		std::cerr << "Error: Could not open file for writing: " << filename_bin << "\n";
		return false;
	}
	session.xml_file.open(filename_xml, std::ios::binary);
	if (!session.xml_file.is_open()) {
		std::cerr << "Error: Could not open file for writing: " << filename_xml << "\n";
		session.state.file.close();
		return false;
	}
	session.state.xml = &session.xml_file;
	/* The same text as doc.save_file() of the whole document, written in pieces. */
	session.xml_file << "<?xml version=\"1.0\"?>\n<cycles>\n";
	session.cycles = session.doc.append_child("cycles");
	return true;
}

static void xml_close(XMLWriteSession& session)
{
	xml_flush(session.state, session.cycles, true);
	session.xml_file << "</cycles>\n";
	session.xml_file.close();
	session.state.xml = nullptr;
	session.state.file.close();
}

void scene_write_xml_begin(Scene* scene, const char* filepath)
{
	if (scene == nullptr || filepath == nullptr || filepath[0] == '\0')
		return;

	delete xml_session;
	xml_session = new XMLWriteSession();
	XMLWriteSession& session = *xml_session;
	session.scene = scene;
	session.filepath = filepath;
	session.state.scene = scene;
	if (!xml_open(session, session.filepath)) {
		delete xml_session;
		xml_session = nullptr;
		return;
	}

	/* The shaders stay in the document until scene_write_xml_file() adds the image pixels;
	 * arrays of their sockets (ramps, curves) go to the binary file now. */
	xml_pending_images = &session.images;
	for (Shader* shader : scene->shaders) {
		xml_node xml_shader = xml_write_node(session.state, shader, session.cycles);
		scene_write_xml_shader_graph(session.state, shader, xml_shader);
	}
	xml_pending_images = nullptr;
	fprintf(stderr, "XML export: %zu shader graphs written before the shader update.\n",
	        scene->shaders.size());
}

void scene_write_xml_file(Scene* scene, const char* filepath)
{
	if (scene == nullptr || filepath == nullptr || filepath[0] == '\0')
		return;

	XMLWriteSession* session = xml_session;
	xml_session = nullptr;
	if (session && (session->scene != scene || session->filepath != filepath)) {
		delete session;
		session = nullptr;
	}

	if (session) {
		for (XMLPendingImage& image : session->images) {
			xml_write_image_node(session->state, image.xnode, image.handle);
		}
		session->images.clear();
	}
	else {
		session = new XMLWriteSession();
		session->scene = scene;
		session->filepath = filepath;
		session->state.scene = scene;
		if (!xml_open(*session, session->filepath)) {
			delete session;
			return;
		}
		scene_write_xml_shaders(session->state, session->cycles);
	}

	xml_flush(session->state, session->cycles, true);
	scene_write_xml_scene(session->state, session->cycles);
	xml_close(*session);
	delete session;
}

CCL_NAMESPACE_END
