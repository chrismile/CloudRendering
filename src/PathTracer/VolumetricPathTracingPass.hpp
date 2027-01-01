/**
 * MIT License
 *
 * Copyright (c) 2021, Christoph Neuhauser, Timm Knörle, Ludwig Leonard
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#ifndef CLOUDRENDERING_VOLUMETRICPATHTRACINGPASS_HPP
#define CLOUDRENDERING_VOLUMETRICPATHTRACINGPASS_HPP

#include <unordered_set>

#include <glm/vec3.hpp>
#include <glm/mat4x4.hpp>

#include <Graphics/Scene/Camera.hpp>
#include <Graphics/Vulkan/Render/Passes/Pass.hpp>
#include <Graphics/Vulkan/Render/Passes/BlitRenderPass.hpp>
#include <Graphics/Vulkan/Utils/Timer.hpp>

#include "Utils/RotationWidget.hpp"
#include "Denoiser/Denoiser.hpp"
#include "RenderSettings.hpp"

namespace sgl {
class PropertyEditor;
namespace vk {
class BlitComputePass;
typedef std::shared_ptr<BlitComputePass> BlitComputePassPtr;
}
}

class CloudData;
typedef std::shared_ptr<CloudData> CloudDataPtr;

class BlitMomentTexturePass;
class SuperVoxelGridResidualRatioTracking;
class SuperVoxelGridDecompositionTracking;
class OctahedralMappingPass;
class OccupationVolumePass;
class OccupancyGridPass;
class MajorantGridPass;
class CameraPoseLinePass;
class NormalizeNormalsPass;

namespace IGFD {
class FileDialog;
}
typedef IGFD::FileDialog ImGuiFileDialog;

enum class FeatureMapTypeVpt {
    RESULT, FIRST_X, FIRST_W, NORMAL, NORMAL_LEN_1, CLOUD_ONLY, DEPTH, DEPTH_FAR,
    FLOW, FLOW_REVERSE, DEPTH_NABLA, DEPTH_FWIDTH, DENSITY, BACKGROUND, REPROJ_UV,
    DEPTH_BLENDED, DEPTH_NEAREST_OPAQUE, ALBEDO,
    TRANSMITTANCE_VOLUME,
    PRIMARY_RAY_ABSORPTION_MOMENTS, SCATTER_RAY_ABSORPTION_MOMENTS
};
const char* const VPT_FEATURE_MAP_NAMES[] = {
        "Result", "First X", "First W", "Normal", "Normal (Length 1)", "Cloud Only", "Depth", "Depth Far",
        "Flow", "Flow Reverse", "Depth (nabla)", "Depth (fwidth)", "Density", "Background", "Reprojected UV",
        "Depth Blended", "Depth Nearest Opaque", "Albedo",
        "Transmittance Volume",
        "Primary Ray Absorption Moments", "Scatter Ray Absorption Moments"
};

struct FeatureMapCorrespondence {
public:
    FeatureMapCorrespondence(const std::vector<std::pair<FeatureMapType, FeatureMapTypeVpt>>& correspondences) {
        for (const auto& correspondence : correspondences) {
            denoiserToVpt.insert(correspondence);
            vptToDenoiser.insert(std::make_pair(correspondence.second, correspondence.first));
        }
    }
    [[nodiscard]] FeatureMapTypeVpt getCorrespondenceVpt(FeatureMapType denoiserType) const {
        auto it = denoiserToVpt.find(denoiserType);
        if (it == denoiserToVpt.end()) {
            return FeatureMapTypeVpt::RESULT;
        }
        return it->second;
    }
    [[nodiscard]] FeatureMapType getCorrespondenceDenoiser(FeatureMapTypeVpt vptType) const {
        auto it = vptToDenoiser.find(vptType);
        if (it == vptToDenoiser.end()) {
            return FeatureMapType::COLOR;
        }
        return it->second;
    }

private:
    std::map<FeatureMapType, FeatureMapTypeVpt> denoiserToVpt;
    std::map<FeatureMapTypeVpt, FeatureMapType> vptToDenoiser;
};

const FeatureMapCorrespondence featureMapCorrespondence({
        {FeatureMapType::COLOR, FeatureMapTypeVpt::RESULT},
        {FeatureMapType::ALBEDO, FeatureMapTypeVpt::ALBEDO},
        {FeatureMapType::FLOW, FeatureMapTypeVpt::FLOW},
        {FeatureMapType::FLOW_REVERSE, FeatureMapTypeVpt::FLOW_REVERSE},
        {FeatureMapType::POSITION, FeatureMapTypeVpt::FIRST_X},
        {FeatureMapType::NORMAL, FeatureMapTypeVpt::NORMAL},
        {FeatureMapType::CLOUDONLY, FeatureMapTypeVpt::CLOUD_ONLY},
        {FeatureMapType::DEPTH, FeatureMapTypeVpt::DEPTH},
        {FeatureMapType::DEPTH_FAR, FeatureMapTypeVpt::DEPTH_FAR},
        {FeatureMapType::DENSITY, FeatureMapTypeVpt::DENSITY},
        {FeatureMapType::BACKGROUND, FeatureMapTypeVpt::BACKGROUND},
        {FeatureMapType::REPROJ_UV, FeatureMapTypeVpt::REPROJ_UV},
        {FeatureMapType::DEPTH_BLENDED, FeatureMapTypeVpt::DEPTH_BLENDED},
        {FeatureMapType::DEPTH_NEAREST_OPAQUE, FeatureMapTypeVpt::DEPTH_NEAREST_OPAQUE},
        {FeatureMapType::DEPTH_NABLA, FeatureMapTypeVpt::DEPTH_NABLA},
        {FeatureMapType::DEPTH_FWIDTH, FeatureMapTypeVpt::DEPTH_FWIDTH},
        {FeatureMapType::UNUSED, FeatureMapTypeVpt::TRANSMITTANCE_VOLUME},
});

class VolumetricPathTracingPass : public sgl::vk::ComputePass {
    friend class OccupationVolumePass;
public:
    explicit VolumetricPathTracingPass(sgl::vk::Renderer* renderer, sgl::CameraPtr* camera);
    ~VolumetricPathTracingPass() override;

    // Public interface.
    void setOutputImage(sgl::vk::ImageViewPtr& colorImage);
    void recreateSwapchain(uint32_t width, uint32_t height) override;
    const CloudDataPtr& getCloudData();
    void setCloudData(const CloudDataPtr& data);
    void setEmissionData(const CloudDataPtr& data);
    void setVptMode(VptMode vptMode);
    void setUseSparseGrid(bool useSparse);
    [[nodiscard]] bool getUseSparseGrid() const { return useSparseGrid; }
    void setSparseGridInterpolationType(GridInterpolationType type);
    void setUseEmptySpaceSkipping(bool _useEmptySpaceSkipping);
    void setCustomSeedOffset(uint32_t offset); //< Additive offset for the random seed in the VPT shader.
    void setUseLinearRGB(bool useLinearRGB);
    void setFileDialogInstance(ImGuiFileDialog* _fileDialogInstance);
    void setDenoiserType(DenoiserType denoiserType);
    void setDenoiserSettings(const std::unordered_map<std::string, std::string>& denoiserSettings);
    void checkRecreateDenoiser();
    void setPyTorchDenoiserModelFilePath(const std::string& denoiserModelFilePath);
    void setOutputForegroundMap(bool _shallOutputForegroundMap);
    inline void setIsIntermediatePass(bool _isIntermediatePass) { isIntermediatePass = _isIntermediatePass; }
    void setSecondaryVolumeDownscalingFactor(uint32_t ds);
    uint32_t getSecondaryVolumeDownscalingFactor();
    size_t getSecondaryVolumeSizeInBytes();
    void setReRender();

    void loadEnvironmentMapImage(const std::string& filename);
    void loadEnvironmentMapImageFromLinearBuffer(
            void* pixelData, uint32_t width, uint32_t height, VkFormat format, bool isLinearRgb);
    void setUseEnvironmentMapFlag(bool useEnvironmentMap);
    void setUseBuiltinEnvironmentMap(const std::string& envMapName);
    void setEnvironmentMapIntensityFactor(float intensityFactor);
    void setEnvironmentMapIntensityFactorRgb(const glm::vec3& rgbFactor);

    // Environment
    void disableEnvMapRot();
    void setEnvMapRotCamera();
    void setEnvMapRotEulerAngles(const glm::vec3& _eulerAngles);
    void setEnvMapRotYawPitchRoll(const glm::vec3& _yawPitchRoll);
    void setEnvMapRotAngleAxis(const glm::vec3& _axis, float _angle);
    void setEnvMapRotQuaternion(const glm::quat& _quaternion);

    void setScatteringAlbedo(glm::vec3 albedo);
    void setExtinctionScale(double extinctionScale);
    void setPhaseG(double phaseG);
    void setExtinctionBase(glm::vec3 extinctionBase);
    void setFeatureMapType(FeatureMapTypeVpt type);
    void setUseFeatureMaps(const std::unordered_set<FeatureMapTypeVpt>& featureMapSet);
    void setPreviousViewProjMatrix(glm::mat4 previousViewProjMatrix);

    void setUseEmission(bool emission);
    void setEmissionStrength(float emissionStrength);
    void setEmissionCap(float emissionCap);
    void setTfScatteringAlbedoStrength(float strength);
    void flipYZ(bool flip);

    // Isosurfaces.
    void setUseIsosurfaces(bool _useIsosurfaces);
    void setIsoValue(float _isoValue);
    void setIsoSurfaceColor(const glm::vec3& _isoSurfaceColor);
    void setIsosurfaceType(IsosurfaceType _isosurfaceType);
    void setSurfaceBrdf(SurfaceBrdf _surfaceBrdf);
    void setBrdfParameter(const std::string& key, const std::string& value);
    void setUseIsosurfaceTf(bool _useIsosurfaceTf);
    void setNumIsosurfaceSubdivisions(int _subdivs);
    void setCloseIsosurfaces(bool _closeIsosurfaces);
    void setUseLegacyNormals(bool _useLegacyNormals);

    [[nodiscard]] float getIsoValue() const { return isoValue; }
    [[nodiscard]] glm::vec3 getIsosurfaceColor() const { return isosurfaceColor; }
    [[nodiscard]] IsosurfaceType getIsosurfaceType() const { return isosurfaceType; }
    [[nodiscard]] bool getUseIsosurfaceTf() const { return useIsosurfaceTf; }

    // Clip Plane
    void setUseClipPlane(bool useClipPlane);
    void setClipPlaneNormal(const glm::vec3& clipPlaneNormal);
    void setClipPlaneDistance(float clipPlaneDistance);

    // For debug rendering.
    void setCameraPoses(const std::vector<CameraPose>& cameraPoses);

    // Called when the camera has moved.
    void onHasMoved();
    /// Returns if the data needs to be re-rendered, but the visualization mapping is valid.
    bool needsReRender() { bool tmp = reRender; reRender = false; return tmp; }
#ifndef DISABLE_IMGUI
    /// Renders the GUI. The "reRender" flag might be set depending on the user's actions.
    bool renderGuiPropertyEditorNodes(sgl::PropertyEditor& propertyEditor);
#endif

    sgl::vk::TexturePtr getFeatureMapTexture(FeatureMapTypeVpt type);

private:
    std::shared_ptr<OctahedralMappingPass> equalAreaPass;

    void loadShader() override;
    void setComputePipelineInfo(sgl::vk::ComputePipelineInfo& pipelineInfo) override {}
    void createComputeData(sgl::vk::Renderer* renderer, sgl::vk::ComputePipelinePtr& computePipeline) override;
    void _render() override;

    sgl::CameraPtr* camera;
    uint32_t customSeedOffset = 0;
    bool reRender = true;

    const glm::ivec2 blockSize2D = glm::ivec2(16, 16);
    sgl::vk::ImageViewPtr sceneImageView;
    CloudDataPtr cloudData;
    CloudDataPtr emissionData;
    FeatureMapTypeVpt featureMapType = FeatureMapTypeVpt::RESULT;
    std::unordered_set<FeatureMapTypeVpt> featureMapSet;
    std::string emissionGridFilenameGui;

    void updateVptMode();
    VptMode vptMode = VptMode::NEXT_EVENT_TRACKING;
    CompositionModel compositionModel = CompositionModel::ALPHA_BLENDING; ///< only for VptMode::RAY_MARCHING_EMISSION_ABSORPTION.
    SpectralDeltaTrackingCollisionProbability sdtCollisionProbability =
            SpectralDeltaTrackingCollisionProbability::PATH_HISTORY_AVG_BASED;
    std::shared_ptr<SuperVoxelGridResidualRatioTracking> superVoxelGridResidualRatioTracking;
    std::shared_ptr<SuperVoxelGridDecompositionTracking> superVoxelGridDecompositionTracking;
    int superVoxelSize = 8;
    const bool clampToZeroBorder = true; ///< Whether to use a zero valued border for densityFieldTexture.

    bool getNeedsGradientField();
    void setGridData();
    void updateGridSampler();
    bool useSparseGrid = false; ///< Use NanoVDB or a dense grid texture?

    GridInterpolationType gridInterpolationType = GridInterpolationType::STOCHASTIC;
    sgl::vk::TexturePtr densityFieldTexture; /// < Dense grid texture.
    sgl::vk::BufferPtr nanoVdbBuffer; /// < Sparse grid buffer.

    sgl::vk::TexturePtr emissionFieldTexture; /// < Dense grid texture.
    sgl::vk::BufferPtr emissionNanoVdbBuffer; /// < Sparse grid buffer.

    /// Optional; only for isosurfaceType == IsosurfaceType::GRADIENT.
    sgl::vk::TexturePtr densityGradientFieldTexture;

    bool flipYZCoordinates = false;

    uint32_t lastViewportWidth = 0, lastViewportHeight = 0;

    void recreateFeatureMaps();
    void checkRecreateFeatureMaps();
    sgl::vk::ImageViewPtr resultImageView;
    sgl::vk::TexturePtr resultImageTexture;
    sgl::vk::TexturePtr resultTexture;
    sgl::vk::ImageViewPtr denoisedImageView;
    sgl::vk::TexturePtr denoisedTexture;
    sgl::vk::TexturePtr accImageTexture;
    sgl::vk::TexturePtr firstXTexture;
    sgl::vk::TexturePtr firstWTexture;
    sgl::vk::TexturePtr normalTexture;
    sgl::vk::TexturePtr normalLen1Texture;
    sgl::vk::TexturePtr cloudOnlyTexture;
    sgl::vk::TexturePtr depthTexture;
    sgl::vk::TexturePtr depthFarTexture;
    sgl::vk::TexturePtr densityTexture;
    sgl::vk::TexturePtr backgroundTexture;
    sgl::vk::TexturePtr reprojUVTexture;
    sgl::vk::TexturePtr depthBlendedTexture;
    sgl::vk::TexturePtr depthNearestOpaqueTexture;
    sgl::vk::TexturePtr flowTexture;
    sgl::vk::TexturePtr flowReverseTexture;
    sgl::vk::TexturePtr depthNablaTexture;
    sgl::vk::TexturePtr depthFwidthTexture;
    sgl::vk::TexturePtr albedoTexture;
    sgl::vk::TexturePtr transmittanceVolumeTexture; //< 3D feature map.
    uint32_t dsSecondaryVolume = 1; //< Downscaling factor for secondary volumes like @see transmittanceVolumeTexture.
    bool accumulateInputs = true;
    bool useGlobalFrameNumber = false;
    uint32_t globalFrameNumber = 0;

    std::string getCurrentEventName();
    int targetNumSamples = 1024;
    int numFeatureMapSamplesPerFrame = 1;
    bool reachedTarget = true;
    bool changedDenoiserSettings = false;
    bool timerStopped = false;
    bool createNewAccumulationTimer = false;
    sgl::vk::TimerPtr accumulationTimer;
    sgl::vk::TimerPtr denoiseTimer;

    glm::vec3 sunlightColor = glm::vec3(1.0f, 0.961538462f, 0.884615385f);
    float sunlightIntensity = 2.6f;
    glm::vec3 sunlightDirection = glm::normalize(glm::vec3(0.5826f, 0.7660f, 0.2717f));
    float cloudExtinctionScale = 1024.0f;
    glm::vec3 cloudExtinctionBase = glm::vec3(1.0, 1.0, 1.0);
    glm::vec3 cloudScatteringAlbedo = glm::vec3(0.9, 0.9, 0.9);
    bool useTfScatteringAlbedoStrength = false;
    float tfScatteringAlbedoStrength = 0.0f;

    bool useEmission = false; ///< Use an emission texture
    float emissionCap = 1;
    float emissionStrength = 1.0f;

    // Environment map data.
    bool isEnvironmentMapLoaded = false;
    bool useEnvironmentMapImage = false;
    BuiltinEnvMap builtinEnvMap = BuiltinEnvMap::DEFAULT;
    bool envMapImageUsesLinearRgb = false;
    bool isEnvMapImageBlack = false; ///< Indicates whether a purely black environment map image was loaded.
    std::string environmentMapFilenameGui;
    std::string loadedEnvironmentMapFilename;
    void createEnvironmentMapOctahedralTexture(uint32_t mip_levels);
    sgl::vk::TexturePtr environmentMapTexture;
    sgl::vk::TexturePtr environmentMapOctahedralTexture;
    bool shallCompressEnvMap = false;
    bool useEnvironmentMapIntensityFactorRgb = false;
    float environmentMapIntensityFactor = 1;
    glm::vec3 environmentMapIntensityFactorRgb = glm::vec3(1.0f);
    bool useEnvMapRot = false;
    bool useEnvMapRotCamera = false; ///< Align envmap with camera orientation.
    glm::mat3 envMapRot = glm::identity<glm::mat3>();
    RotationWidget envMapRotWidget;
    bool useTransferFunctionCached = false;
    ImGuiFileDialog* fileDialogInstance = nullptr;

    // Light data.
    size_t numLightsCached = 0; ///< Use lights specified in light editor widget.

    std::shared_ptr<NormalizeNormalsPass> normalizeNormalsPass;
    sgl::vk::BlitRenderPassPtr blitResultRenderPass;
    // Use the two passes below if a compute queue is used and raster-blitting is not available.
    sgl::vk::BlitComputePassPtr resultImageBlitPass;
    sgl::vk::BlitComputePassPtr denoisedImageBlitPass;
    std::shared_ptr<BlitMomentTexturePass> blitPrimaryRayMomentTexturePass;
    std::shared_ptr<BlitMomentTexturePass> blitScatterRayMomentTexturePass;

    // For debug rendering.
    std::shared_ptr<CameraPoseLinePass> cameraPoseLinePass;
    bool cameraPosesSet = false;

    void createDenoiser();
    void setDenoiserFeatureMaps();
    void checkResetDenoiserFeatureMaps();
    DenoiserType denoiserType = DenoiserType::EAW;
    std::unordered_map<std::string, std::string> denoiserSettings;
    bool useDenoiser = true;
    bool isIntermediatePass = false; //< Whether this rendering pass should not yet use the denoiser.
    bool denoiserChanged = false, denoiserSettingsChanged = false;
    bool denoiseAlpha = false;
    bool shallOutputForegroundMap = false;
    std::shared_ptr<Denoiser> denoiser;
    std::vector<bool> featureMapUsedArray;
    std::string pytorchDenoiserModelFilePath; //< Delayed loading.

    // Isosurface data.
    bool useIsosurfaces = false;
    float isoValue = 0.5f;
    float isoStepWidth = 0.25f;
    float maxAoDist = 0.05f;
    int numAoSamples = 4;
    bool useAoDist = false;
    bool useLegacyNormals = false;
    glm::vec3 isosurfaceColor = glm::vec3(0.4f, 0.4f, 0.4f);
    IsosurfaceType isosurfaceType = IsosurfaceType::DENSITY;
    SurfaceBrdf surfaceBrdf = SurfaceBrdf::LAMBERTIAN;
    bool useIsosurfaceTf = false;
    float minGradientVal = 0.0f, maxGradientVal = 1.0f;
    int numIsosurfaceSubdivisions = 2;
    bool closeIsosurfaces = false;

    // Occupancy grid.
    void setOccupancyGridConfig();
    bool useEmptySpaceSkipping = false;
    std::shared_ptr<OccupancyGridPass> occupancyGridPass;

    // Local density bounds for the shadow rays and path steps of next event tracking (see MajorantGridPass).
    void setMajorantGridConfig();
    /**
     * Whether next event tracking shall use the table of local density bounds for the current mode, volume and
     * extinction. In a very thin volume it shall not: one step with the bound of the whole volume is then as long as
     * a block of the table or longer, so the walk from block to block needs more loop passes than it saves steps.
     * Without the table the shader is compiled with the loops that use the bound of the whole volume.
     * Thin means: extinction x shortest edge of a block (in the units of the box, like the extinction) is below the
     * limit of the mode. Nothing else enters the test, in particular not the transfer function: a volume that is
     * transparent because of its transfer function is where the table saves most.
     */
    [[nodiscard]] bool getShallUseShadowMajorantGrid() const;
    bool useShadowMajorantGrid = false; ///< Set in loadShader; the shader then has USE_SHADOW_MAJORANT_GRID.
    /*
     * The limits were measured against the loops without the table (same error in how much less time) on two CT
     * scans with a transfer function and on two clouds, with the extinction scaled down.
     * - Next event tracking (table for path steps and shadow rays): 0.55. From this value on the slower of the two
     *   scans is as fast with the table as without it; the other scan gains from about 0.45 on and loses that small
     *   gain just below the limit. A cloud in sunlight breaks even only at about 1.2: between 0.55 and 1.2 it was
     *   measured 5 to 12% slower with the table.
     * - Its spectral mode (table for the shadow rays only, so there is less to gain): 1.5, set by the cloud in
     *   sunlight, which was up to 20% slower with the table below that. The scans break even at about 0.5 and 0.8,
     *   so between these values and 1.5 they lose a gain of up to 1.6.
     * Not covered: a dense cloud lit by the sky alone is slower with the table up to about 1 also in the mode that is
     * not spectral (measured: 0.7 times the speed at 0.55).
     */
    static constexpr float thinVolumeLimit = 0.55f;
    static constexpr float thinVolumeLimitSpectral = 1.5f;
    std::shared_ptr<MajorantGridPass> majorantGridPass;

    // Clip Plane
    bool useClipPlane = false;
    glm::vec3 clipPlaneNormal = glm::vec3(1.0f, 0.0f, 0.0f);
    float clipPlaneDistance = 0.0f;

    glm::mat4 previousViewProjMatrix = glm::zero<glm::mat4>();

    // Disney BRDF
    float subsurface = 0.0;
    float metallic = 0.0;
    float specular = 0.5;
    float specularTint = 0.0;
    float roughness = 0.5;
    float anisotropic = 0.0;
    float sheen = 0.0;
    float sheenTint = 0.5;
    float clearcoat = 0.0;
    float clearcoatGloss = 1.0;

    // Uniform buffer object storing the scene and camera settings.
    struct UniformData {
        glm::mat4 inverseViewProjMatrix;
        glm::mat4 previousViewProjMatrix;
        glm::mat4 inverseTransposedViewMatrix;
        glm::mat4 inverseViewMatrix;
        glm::mat4 viewMatrix;

        // Cloud properties
        glm::vec3 boxMin; float voxelValueMin;
        glm::vec3 boxMax; float voxelValueMax;
        glm::vec3 gridMin; float minGradientVal;
        glm::vec3 gridMax; float maxGradientVal;
        glm::vec3 emissionBoxMin; float pad4;
        glm::vec3 emissionBoxMax; float pad5;
        glm::vec3 extinction; float tfScatteringAlbedoStrength;
        glm::vec3 scatteringAlbedo;

        float G = 0.5f; // 0.875f
        glm::vec3 sunDirection; float pad7;
        glm::vec3 sunIntensity; float pad8;
        glm::vec3 environmentMapIntensityFactor; float pad9;
        float envMapDirRot[12]; //< Environment map sampling direction rotation matrix (mat3).
        float invEnvMapDirRot[12]; //< Inverse of matrix above.

        float emissionCap;
        float emissionStrength;
        int numFeatureMapSamplesPerFrame;

        // Whether to use linear RGB or sRGB.
        int useLinearRGB;

        // For decomposition and residual ratio tracking.
        glm::ivec3 superVoxelSize; int pad10;
        glm::ivec3 superVoxelGridSize; int pad11;

        glm::ivec3 gridResolution;
        uint32_t isEnvMapBlack = 0; //< Info for sampling environment map vs. single light sources.
        glm::vec3 voxelTexelSize;
        float farDistance;

        // Isosurfaces.
        glm::vec3 isosurfaceColor;
        float isoValue = 0.5f;
        float isoStepWidth = 0.25f;
        float maxAoDist = 0.05f;
        int numAoSamples = 4;

        // Clip Plane
        int32_t useClipPlane;
        glm::vec3 clipPlaneNormal;
        float clipPlaneDistance;

        // Disney BRDF
        float subsurface = 0.0;
        float metallic = 0.0;
        float specular = 0.5;
        float specularTint = 0.0;
        float roughness = 0.5;
        float anisotropic = 0.0;
        float sheen = 0.0;
        float sheenTint = 0.5;
        glm::vec3 camForward;
        float clearcoat = 0.0;
        float clearcoatGloss = 1.0;
        float pad15, pad16, pad17;
    };
    UniformData uniformData{};
    sgl::vk::BufferPtr uniformBuffer;

    struct FrameInfo {
        uint32_t frameCount;
        uint32_t globalFrameNumber;
        glm::uvec2 padding;
    };
    FrameInfo frameInfo{};
    sgl::vk::BufferPtr frameInfoBuffer;

    struct MomentUniformData {
        glm::vec4 wrapping_zone_parameters;
    };
    MomentUniformData momentUniformData{};
    sgl::vk::BufferPtr momentUniformDataBuffer;
};

class BlitMomentTexturePass : public sgl::vk::BlitRenderPass {
public:
    explicit BlitMomentTexturePass(sgl::vk::Renderer* renderer, std::string prefix);

    enum class MomentType {
        NONE, POWER, TRIGONOMETRIC
    };

    // Public interface.
    void setOutputImage(sgl::vk::ImageViewPtr& colorImage) override;
    void setVisualizeMomentTexture(bool visualizeMomentTexture);
    void renderOptional(); ///< Calls 'render' if the moment texture is set.
    [[nodiscard]] inline MomentType getMomentType() const { return momentType; }
    [[nodiscard]] inline int getNumMoments() const { return numMoments; }
    inline sgl::vk::TexturePtr getMomentTexture() { return momentTexture; }

#ifndef DISABLE_IMGUI
    /// Renders the GUI. Returns whether re-rendering has become necessary due to the user's actions.
    bool renderGuiPropertyEditorNodes(
            sgl::PropertyEditor& propertyEditor, bool& shallRecreateMomentTexture, bool& momentTypeChanged);
#endif

private:
    void createRasterData(sgl::vk::Renderer* renderer, sgl::vk::GraphicsPipelinePtr& graphicsPipeline) override;
    void _render() override;
    void recreateMomentTexture();

    const char* const MOMENT_TYPE_NAMES[3] = {
            "None", "Power", "Trigonometric"
    };
    const int NUM_MOMENTS_SUPPORTED[3] = {
            4, 6, 8
    };
    const char* const NUM_MOMENTS_NAMES[3] = {
            "4", "6", "8"
    };

    std::string prefix; ///< What moments - e.g., "primary", "scatter" for primary and scatter ray moments.
    bool visualizeMomentTexture = false;
    MomentType momentType = MomentType::NONE;
    int numMomentsIdx = 2;
    int numMoments = 8;
    int selectedMomentBlitIdx = 0;
    sgl::vk::TexturePtr momentTexture;
};

class OctahedralMappingPass : public sgl::vk::ComputePass {
public:
    explicit OctahedralMappingPass(sgl::vk::Renderer* renderer);
    void setInputImage(const sgl::vk::TexturePtr& _inputImage);
    void setOutputImage(sgl::vk::ImageViewPtr& colorImage);
protected:
    void loadShader() override;
    void createComputeData(sgl::vk::Renderer* renderer, sgl::vk::ComputePipelinePtr& computePipeline) override;
    void _render() override;

private:
    const int BLOCK_SIZE = 16;
    bool useEnvironmentMapImage;
    sgl::vk::TexturePtr inputImage;
    sgl::vk::ImageViewPtr outputImage;
};

#endif //CLOUDRENDERING_VOLUMETRICPATHTRACINGPASS_HPP
