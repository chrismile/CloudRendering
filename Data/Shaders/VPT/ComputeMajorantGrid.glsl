/**
 * MIT License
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

/*
 * Builds the table of local density bounds used by next event tracking: by its shadow rays, and by the path steps of
 * the mode that is not spectral (there the bound must hold in every block, see NextEventTracking.glsl).
 *
 * One entry per block of blockSize^3 voxels: an upper bound of |density| for every density lookup whose position
 * lies in the block. "Density" is what the path tracer multiplies with the extinction: the normalized voxel value,
 * or the opacity of the transfer function at that value.
 *
 * Why the bound is safe:
 * - A lookup at a position inside the block reads voxels of the block and of a rim of one voxel around it, for all
 *   three interpolation types (nearest; nearest with a random offset of up to half a voxel; trilinear). The rim also
 *   leaves half a voxel of slack for rounding of the position. So the loop below covers blockSize + 2 voxels per axis.
 * - Voxels outside the grid read as 0 (sampler with CLAMP_TO_BORDER and a transparent black border).
 * - Trilinear interpolation stays between the smallest and the largest voxel it reads.
 * - Transfer function: the lookup is a linear interpolation between two neighboring entries, so it is at most the
 *   largest entry in the range of entries that the value range [min, max] of the block can touch (one more entry
 *   on each side for rounding).
 */

-- Compute

#version 450

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout(binding = 0) uniform sampler3D gridImage;

#ifdef USE_TRANSFER_FUNCTION
layout(binding = 1) uniform sampler1DArray transferFunctionTexture;
#endif

layout(binding = 2, r32f) uniform writeonly image3D majorantGridImage;

layout(binding = 3) uniform Parameters {
    float voxelValueMin;
    float voxelValueMax;
    int blockSize;
    int padding;
} parameters;

void main() {
    const ivec3 blockIdx = ivec3(gl_GlobalInvocationID.xyz);
    const ivec3 numBlocks = imageSize(majorantGridImage);
    if (any(greaterThanEqual(blockIdx, numBlocks))) {
        return;
    }

    const ivec3 gridSize = textureSize(gridImage, 0);
    const ivec3 first = blockIdx * parameters.blockSize - ivec3(1);
    const ivec3 last = blockIdx * parameters.blockSize + ivec3(parameters.blockSize);

    // Smallest and largest raw voxel value that a lookup in this block can read.
    float rawMin = 3.4e38;
    float rawMax = -3.4e38;
    for (int z = first.z; z <= last.z; z++) {
        for (int y = first.y; y <= last.y; y++) {
            for (int x = first.x; x <= last.x; x++) {
                ivec3 voxelIdx = ivec3(x, y, z);
                float value = 0.0;
                if (all(greaterThanEqual(voxelIdx, ivec3(0))) && all(lessThan(voxelIdx, gridSize))) {
                    value = texelFetch(gridImage, voxelIdx, 0).x;
                }
                rawMin = min(rawMin, value);
                rawMax = max(rawMax, value);
            }
        }
    }

    // The same normalization as sampleGridImage in VptUtils.glsl.
    float normA = (rawMin - parameters.voxelValueMin) / (parameters.voxelValueMax - parameters.voxelValueMin);
    float normB = (rawMax - parameters.voxelValueMin) / (parameters.voxelValueMax - parameters.voxelValueMin);
    float normMin = min(normA, normB);
    float normMax = max(normA, normB);

#ifdef USE_TRANSFER_FUNCTION
    // Largest opacity of the transfer function (layer 0, as used for the volume) over [normMin, normMax].
    const int numEntries = textureSize(transferFunctionTexture, 0).x;
    int entryFirst = int(floor(clamp(normMin, 0.0, 1.0) * float(numEntries) - 0.5)) - 1;
    int entryLast = int(floor(clamp(normMax, 0.0, 1.0) * float(numEntries) - 0.5)) + 2;
    entryFirst = clamp(entryFirst, 0, numEntries - 1);
    entryLast = clamp(entryLast, 0, numEntries - 1);
    float bound = 0.0;
    for (int entry = entryFirst; entry <= entryLast; entry++) {
        bound = max(bound, abs(texelFetch(transferFunctionTexture, ivec2(entry, 0), 0).a));
    }
#else
    float bound = max(abs(normMin), abs(normMax));
#endif

    imageStore(majorantGridImage, blockIdx, vec4(bound));
}
