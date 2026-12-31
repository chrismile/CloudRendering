/*
 * BSD 2-Clause License
 *
 * Copyright (c) 2024, Christoph Neuhauser
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * * Redistributions of source code must retain the above copyright notice, this
 *   list of conditions and the following disclaimer.
 *
 * * Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef CLOUDRENDERING_OCCUPANCYGRID_HPP
#define CLOUDRENDERING_OCCUPANCYGRID_HPP

#include <cstdint>
#include <vector>

#include <glm/vec3.hpp>

#include <Graphics/Vulkan/Render/Passes/Pass.hpp>

#include "RenderSettings.hpp"

class CloudData;
typedef std::shared_ptr<CloudData> CloudDataPtr;

struct OccupancyGridConfig {
    CloudDataPtr cloudData;
    bool useSparseGrid = false; ///< Use NanoVDB or a dense grid texture?

    sgl::vk::TexturePtr densityFieldTexture; /// < Dense grid texture.
    sgl::vk::BufferPtr nanoVdbBuffer; /// < Sparse grid buffer.
    /// Optional; only for isosurfaceType == IsosurfaceType::GRADIENT.
    sgl::vk::TexturePtr densityGradientFieldTexture;

    bool useIsosurfaces = false;
    float isoValue = 0.5f;
    IsosurfaceType isosurfaceType = IsosurfaceType::DENSITY;
    float voxelValueMin = 0.0f, voxelValueMax = 1.0f;
    float minGradientVal = 0.0f, maxGradientVal = 1.0f;
};

class OccupancyGridPass : public sgl::vk::ComputePass {
public:
    explicit OccupancyGridPass(sgl::vk::Renderer* renderer);
    void renderIfNecessary();
    const sgl::vk::ImageViewPtr& getOccupancyGridImage();
    [[nodiscard]] inline uint32_t getBlockSize() const { return occupancyGridSize; }
    [[nodiscard]] inline glm::ivec3 getSuperVoxelSize() const { return glm::ivec3(int(getBlockSize())); }
    [[nodiscard]] inline glm::ivec3 getSuperVoxelGridSize() const {
        const auto& imageSettings = occupancyGridImage->getImage()->getImageSettings();
        return { int(imageSettings.width), int(imageSettings.height), int(imageSettings.depth) };
    }

    void setConfig(const OccupancyGridConfig& config);

protected:
    void loadShader() override;
    void createComputeData(sgl::vk::Renderer* renderer, sgl::vk::ComputePipelinePtr& computePipeline) override;
    void _render() override;

private:
    uint32_t subgroupSize;
    const uint32_t occupancyGridSize = 8; // In 3D: 8*8*8.

    sgl::vk::ImageViewPtr occupancyGridImage;
    bool isDirty = true;
    OccupancyGridConfig config{};

    struct UniformData {
        // Cloud properties.
        float voxelValueMin;
        float voxelValueMax;

        // Isosurfaces.
        float isoValue = 0.5f;
        float pad0;
    };
    UniformData uniformData{};
    sgl::vk::BufferPtr uniformBuffer;
};


/**
 * Table of local density bounds for the shadow rays and path steps of next event tracking (dense grids only).
 * One entry per block of blockSize^3 voxels; see ComputeMajorantGrid.glsl for what is stored and why it is safe.
 * The table depends on the density texture, on the value range used for normalization and on the transfer function.
 * It is rebuilt on the graphics card, in the command buffer of the frame that first sees a change of one of them.
 */
struct MajorantGridConfig {
    sgl::vk::TexturePtr densityFieldTexture;
    /// The transfer function texture, or an empty pointer if no transfer function is used.
    sgl::vk::TexturePtr transferFunctionTexture;
    /// Copy of the transfer function entries; only used to notice a change of the texture content.
    std::vector<uint16_t> transferFunctionEntries;
    float voxelValueMin = 0.0f, voxelValueMax = 1.0f;
};

class MajorantGridPass : public sgl::vk::ComputePass {
public:
    explicit MajorantGridPass(sgl::vk::Renderer* renderer);
    /// The density texture was replaced: drop all references to the old one; the table gets a new image.
    void onDensityFieldChanged();
    /// Marks the table for a rebuild if the configuration differs from the one of the last call.
    void setConfig(const MajorantGridConfig& _config);
    /// Rebuild the table on the next call of renderIfNecessary, also if the configuration did not change.
    inline void setRebuildNeeded() { isDirty = true; }
    void renderIfNecessary();
    /// Creates the image on the first call after onDensityFieldChanged.
    const sgl::vk::ImageViewPtr& getMajorantGridImage(const sgl::vk::TexturePtr& densityFieldTexture);
    [[nodiscard]] static inline uint32_t getBlockSize() { return majorantGridBlockSize; }

protected:
    void loadShader() override;
    void createComputeData(sgl::vk::Renderer* renderer, sgl::vk::ComputePipelinePtr& computePipeline) override;
    void _render() override;

private:
    static const uint32_t majorantGridBlockSize = 8; // In 3D: 8*8*8.
    static const uint32_t localGroupSize = 4; // local_size_{x,y,z} in ComputeMajorantGrid.glsl.

    sgl::vk::ImageViewPtr majorantGridImage;
    bool isDirty = true;
    MajorantGridConfig config{};
    /// Whether the shader that is loaded was compiled with USE_TRANSFER_FUNCTION (set in loadShader).
    bool shaderUsesTransferFunction = false;

    struct UniformData {
        float voxelValueMin = 0.0f;
        float voxelValueMax = 1.0f;
        int32_t blockSize = int32_t(majorantGridBlockSize);
        int32_t padding = 0;
    };
    UniformData uniformData{};
    sgl::vk::BufferPtr uniformBuffer;
};

#endif //CLOUDRENDERING_OCCUPANCYGRID_HPP
