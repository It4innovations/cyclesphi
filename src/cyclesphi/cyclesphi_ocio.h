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

#pragma once

#include <string>
#include <vector>

// Bakes Blender's viewport color management (scene_linear -> look -> view -> display) of the
// current OCIO config ($OCIO) into a 3D LUT over a log2 shaper, as expected by
// TcpConnection::set_display_lut(). Exposure and gamma are not part of the LUT (they are applied
// per frame on the GPU). Empty strings select the config defaults, look "None" disables the look.
// Returns false (and an error message) if OCIO is not available or the names are unknown.
bool cyclesphi_bake_display_lut(const std::string &display,
                                const std::string &view,
                                const std::string &look,
                                int size,
                                float log2_min,
                                float log2_max,
                                std::vector<float> &lut,
                                std::string &message);
