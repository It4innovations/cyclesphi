// #####################################################################################################################
// # Copyright(C) 2011-2026 IT4Innovations National Supercomputing Center, VSB - Technical University of Ostrava
// #
// # This program is free software : you can redistribute it and/or modify
// # it under the terms of the GNU General Public License as published by
// # the Free Software Foundation, either version 3 of the License, or
// # (at your option) any later version.
// #
// # This program is distributed in the hope that it will be useful,
// # but WITHOUT ANY WARRANTY; without even the implied warranty of
// # MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.See the
// # GNU General Public License for more details.
// #
// # You should have received a copy of the GNU General Public License
// # along with this program.  If not, see <https://www.gnu.org/licenses/>.
// #
// #####################################################################################################################

// Kept in its own translation unit: cyclesphi_common.h redefines CUDA keywords which must not
// leak into the OpenColorIO headers.

#include "cyclesphi_ocio.h"

#include <cmath>

#ifdef WITH_OCIO
#  include <OpenColorIO/OpenColorIO.h>
namespace OCIO = OCIO_NAMESPACE;
#endif

#ifdef WITH_OCIO
static bool has_view(const OCIO::ConstConfigRcPtr &config,
                     const std::string &display,
                     const std::string &view)
{
  const int n = config->getNumViews(display.c_str());
  for (int i = 0; i < n; i++) {
    if (view == config->getView(display.c_str(), i)) {
      return true;
    }
  }
  return false;
}
#endif

bool cyclesphi_bake_display_lut(const std::string &display_in,
                                const std::string &view_in,
                                const std::string &look_in,
                                int size,
                                float log2_min,
                                float log2_max,
                                std::vector<float> &lut,
                                std::string &message)
{
#ifdef WITH_OCIO
  try {
    OCIO::ConstConfigRcPtr config = OCIO::GetCurrentConfig();
    if (!config) {
      message = "no OCIO config (set $OCIO)";
      return false;
    }

    std::string display = display_in;
    bool display_found = false;
    for (int i = 0; i < config->getNumDisplays(); i++) {
      if (display == config->getDisplay(i)) {
        display_found = true;
      }
    }
    if (!display_found) {
      message += "unknown display '" + display + "', using '" + config->getDefaultDisplay() + "'. ";
      display = config->getDefaultDisplay();
    }

    std::string view = view_in;
    if (!has_view(config, display, view)) {
      message += "unknown view '" + view + "' for display '" + display + "', using '" +
                 config->getDefaultView(display.c_str()) + "'. ";
      view = config->getDefaultView(display.c_str());
    }

    /* Same construction as Blender's OCIOImpl::createDisplayProcessor (exposure and gamma are
     * applied separately on the GPU). */
    OCIO::GroupTransformRcPtr group = OCIO::GroupTransform::Create();
    std::string input = OCIO::ROLE_SCENE_LINEAR;

    bool use_look = !look_in.empty() && look_in != "None";
    if (use_look) {
      const char *look_output = OCIO::LookTransform::GetLooksResultColorSpace(
          config, config->getCurrentContext(), look_in.c_str());
      if (look_output != nullptr && look_output[0] != 0) {
        OCIO::LookTransformRcPtr lt = OCIO::LookTransform::Create();
        lt->setSrc(input.c_str());
        lt->setDst(look_output);
        lt->setLooks(look_in.c_str());
        group->appendTransform(lt);
        input = look_output;
      }
      else {
        use_look = false;
      }
    }

    OCIO::DisplayViewTransformRcPtr dvt = OCIO::DisplayViewTransform::Create();
    dvt->setSrc(input.c_str());
    dvt->setLooksBypass(use_look);
    dvt->setView(view.c_str());
    dvt->setDisplay(display.c_str());
    group->appendTransform(dvt);

    OCIO::ConstProcessorRcPtr processor = config->getProcessor(group);
    OCIO::ConstCPUProcessorRcPtr cpu = processor->getOptimizedCPUProcessor(
        OCIO::BIT_DEPTH_F32, OCIO::BIT_DEPTH_F32, OCIO::OPTIMIZATION_DEFAULT);

    const size_t n = (size_t)size * size * size;
    lut.resize(n * 3);

    std::vector<float> axis(size);
    for (int i = 0; i < size; i++) {
      axis[i] = std::exp2(log2_min + (log2_max - log2_min) * (float)i / (float)(size - 1));
    }

    size_t k = 0;
    for (int b = 0; b < size; b++) {
      for (int g = 0; g < size; g++) {
        for (int r = 0; r < size; r++) {
          lut[k++] = axis[r];
          lut[k++] = axis[g];
          lut[k++] = axis[b];
        }
      }
    }

    OCIO::PackedImageDesc img(lut.data(), (long)n, 1, 3);
    cpu->apply(img);

    message += "display '" + display + "', view '" + view + "', look '" +
               (use_look ? look_in : std::string("None")) + "'";
    return true;
  }
  catch (OCIO::Exception &e) {
    message += std::string("OCIO error: ") + e.what();
    return false;
  }
#else
  (void)display_in;
  (void)view_in;
  (void)look_in;
  (void)size;
  (void)log2_min;
  (void)log2_max;
  lut.clear();
  message = "cyclesphi built without OpenColorIO";
  return false;
#endif
}
