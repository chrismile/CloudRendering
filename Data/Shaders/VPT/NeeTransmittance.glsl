// Pathtracing with Delta tracking and Spectral tracking.
#if defined(USE_NEXT_EVENT_TRACKING) || defined(USE_NEXT_EVENT_TRACKING_SPECTRAL)

#ifdef USE_SHADOW_MAJORANT_GRID

/*
 * Shadow rays with local step sizes.
 *
 * The estimator is the same as in the code further below (ratio tracking: at every tentative collision the
 * transmittance is multiplied by 1 - density / bound), and it is unbiased for every positive bound. The only change is
 * the bound that sets the step size: instead of the bound of the whole volume, each block of voxels has its own
 * (majorantGridImage), so thin parts are crossed in few steps and empty blocks in one.
 * The ray walks through the blocks (3D DDA). The optical depth to the next tentative collision, tau, is drawn once and
 * used up block by block, which is a valid way to sample a piecewise constant collision rate.
 *
 * This function is called by the spectral mode. The mode that is not spectral has the same estimator written into
 * the loop of its path (nextEventTracking in NextEventTracking.glsl), where it shares the walk through the blocks.
 */

// The density lookup of the original shadow ray, and the mapping from box coordinates in [0, 1]^3 to the texture
// coordinates that this lookup uses (the walk through the blocks must use the same mapping).
#ifdef USE_TRANSFER_FUNCTION
// sampleCloudDensityEmission applies neither FLIP_YZ nor gridMin/gridMax.
#define sampleShadowRayDensity(pos) sampleCloudDensityEmission(pos).a
#define boxToGridCoord(c) (c)
#define boxToGridDir(c) (c)
#else
#define sampleShadowRayDensity(pos) sampleCloud(pos)
#if defined(FLIP_YZ)
#define boxToGridCoord(c) ((c).xzy * (parameters.gridMax - parameters.gridMin) + parameters.gridMin)
#define boxToGridDir(c) ((c).xzy * (parameters.gridMax - parameters.gridMin))
#else
#define boxToGridCoord(c) ((c) * (parameters.gridMax - parameters.gridMin) + parameters.gridMin)
#define boxToGridDir(c) ((c) * (parameters.gridMax - parameters.gridMin))
#endif
#endif

float calculateTransmittanceLocal(vec3 x, vec3 w, float maxDist) {
    float tMin, tMax;
    if (!rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
        return 1.0;
    }
    const float tEnd = min(tMax, maxDist);
    if (tEnd <= tMin) {
        return 1.0;
    }

    // The ray in block coordinates of the table: blockPosition(t) = blockOrigin + blockDir * t.
    const vec3 boxDelta = parameters.boxMax - parameters.boxMin;
    const vec3 blocksPerGrid = vec3(textureSize(gridImage, 0)) / float(SHADOW_MAJORANT_BLOCK_SIZE);
    const vec3 blockOrigin = boxToGridCoord((x - parameters.boxMin) / boxDelta) * blocksPerGrid;
    const vec3 blockDir = boxToGridDir(w / boxDelta) * blocksPerGrid;
    const ivec3 numBlocks = imageSize(majorantGridImage);

    float t = tMin;
    ivec3 blockIdx = clamp(ivec3(floor(blockOrigin + blockDir * t)), ivec3(0), numBlocks - ivec3(1));
    // Per axis: the ray parameter at which the next block begins, and the distance between two block borders.
    const bvec3 isParallel = lessThan(abs(blockDir), vec3(1e-12));
    const vec3 invBlockDir = vec3(1.0) / mix(blockDir, vec3(1.0), isParallel);
    const ivec3 blockStep = mix(ivec3(sign(blockDir)), ivec3(0), isParallel);
    const vec3 tDelta = abs(invBlockDir);
    vec3 tNext = mix((vec3(blockIdx) + step(vec3(0.0), blockDir) - blockOrigin) * invBlockDir, vec3(3.0e38), isParallel);

    float transmittance = 1.0;
    // Optical depth, measured with the local bounds, up to the next tentative collision.
    float tau = -log(max(0.0000000001, 1 - random()));

    // A ray crosses at most numBlocks.x + numBlocks.y + numBlocks.z blocks; the limit is only a guard against a
    // ray with invalid numbers.
    const int maxNumBlocks = numBlocks.x + numBlocks.y + numBlocks.z + 2;
    for (int blockCount = 0; blockCount < maxNumBlocks; blockCount++) {
        const float tExit = min(min(tNext.x, tNext.y), min(tNext.z, tEnd));
        const float densityBound = imageLoad(majorantGridImage, blockIdx).x;
        const float majorant = parameters.extinction.x * densityBound;
        // A bound of zero means that every lookup in this block returns zero: nothing to do.
        if (majorant > 0.0 && majorant < 3.0e38) {
            while (true) {
                const float tCollision = t + tau / majorant;
                if (tCollision >= tExit) {
                    // No further tentative collision in this block: use up its part of tau.
                    tau = max(tau - max(tExit - t, 0.0) * majorant, 0.0);
                    break;
                }
                t = tCollision;
                const float density = sampleShadowRayDensity(x + w * t);
                transmittance *= 1.0 - density / densityBound;
                if (transmittance == 0.0) {
                    return 0.0; // All further factors are finite, so the product stays zero.
                }
                tau = -log(max(0.0000000001, 1 - random()));
            }
        }
        if (tExit >= tEnd) {
            break;
        }
        t = max(t, tExit);

        // Go to the next block along the ray.
        if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
            blockIdx.x += blockStep.x;
            tNext.x += tDelta.x;
        } else if (tNext.y <= tNext.z) {
            blockIdx.y += blockStep.y;
            tNext.y += tDelta.y;
        } else {
            blockIdx.z += blockStep.z;
            tNext.z += tDelta.z;
        }
        if (any(lessThan(blockIdx, ivec3(0))) || any(greaterThanEqual(blockIdx, numBlocks))) {
            break;
        }
    }
    return transmittance;
}

float calculateTransmittance(vec3 x, vec3 w) {
    return calculateTransmittanceLocal(x, w, 3.0e38);
}

#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
float calculateTransmittanceDistance(vec3 x, vec3 w, float maxDist) {
    return calculateTransmittanceLocal(x, w, maxDist);
}
#endif

#else // !defined(USE_SHADOW_MAJORANT_GRID)

#ifndef USE_OCCUPANCY_GRID
float calculateTransmittance(vec3 x, vec3 w) {
    float majorant = parameters.extinction.x;
    float absorptionAlbedo = 1.0 - parameters.scatteringAlbedo.x;
    float scatteringAlbedo = parameters.scatteringAlbedo.x;
    float PA = absorptionAlbedo * parameters.extinction.x;
    float PS = scatteringAlbedo * parameters.extinction.x;

    float transmittance = 1.0;
    float rr_factor = 1.0;

#ifdef USE_ISOSURFACES
    float lastScalarSign, currentScalarSign;
    bool isFirstPoint = true;
#endif
#ifdef CLOSE_ISOSURFACES
    bool isFirstPointFromOutside = true;
#endif

    float tMin, tMax;
    if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
        x += w * tMin;
        float d = tMax - tMin;

        float targetThroughput = 0.1;

        while (true) {
            float t = -log(max(0.0000000001, 1 - random())) / majorant;

            if (t > d) {
                break;
            }

            /*if (transmittance * rr_factor < targetThroughput) {
                float rr_survive_prob = (transmittance * rr_factor) / targetThroughput;
                if (random() > rr_survive_prob) {
                    return 0;
                }else {
                    rr_factor /= rr_survive_prob;
                }
            }*/

            vec3 xNew = x + w * t;

#ifdef USE_TRANSFER_FUNCTION
            vec4 densityEmission = sampleCloudDensityEmission(xNew);
            float density = densityEmission.a;
#else
            float density = sampleCloud(xNew);
#endif

#ifdef USE_ISOSURFACES
            //#if defined(ISOSURFACE_TYPE_DENSITY) && !defined(USE_TRANSFER_FUNCTION)
            //            float scalarValue = density;
            //#else
            //            float scalarValue = sampleCloudIso(xNew);
            //#endif
            const int isoSubdivs = 2;
            bool foundHit = false;
            for (int subdiv = 0; subdiv < isoSubdivs; subdiv++) {
                vec3 x0 = mix(x, xNew, float(subdiv) / float(isoSubdivs));
                vec3 x1 = mix(x, xNew, float(subdiv + 1) / float(isoSubdivs));
                float scalarValue = sampleCloudIso(x1);

                currentScalarSign = sign(scalarValue - parameters.isoValue);
                if (isFirstPoint) {
                    isFirstPoint = false;
                    lastScalarSign = currentScalarSign;
                }

                if (lastScalarSign != currentScalarSign) {
                    refineIsoSurfaceHit(x1, x0, currentScalarSign);
                    x = x1;
#define USE_TRANSMITTANCE_DELTA_TRACKING
#if defined(ISOSURFACE_USE_TF) && defined(USE_TRANSFER_FUNCTION)
                    float opacity = 1.0 - sampleIsoOpacityTF(x);
                    if (opacity < 1e-4) {
                        return 0;
                    }
#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
                    if (random() > opacity) {
                        return 0;
                    }
#else
                    transmittance *= opacity;
#endif
#endif
                    isFirstPoint = true;
                    break;
                }
            }
#endif

            x = xNew;

            float sigma_a = PA * density;
            float sigma_s = PS * density;
            float sigma_n = majorant - parameters.extinction.x * density;

            float Pa = sigma_a / majorant;
            float Ps = sigma_s / majorant;
            float Pn = sigma_n / majorant;

#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
            if (random() > Pn) {
                return 0;
            }
#else
            transmittance *= Pn;
#endif

            d -= t;
        }
    }
    return transmittance * rr_factor;
}
#else // defined(USE_OCCUPANCY_GRID) - use empty space skipping
float calculateTransmittance(vec3 x, vec3 w) {
    float majorant = parameters.extinction.x;
    float absorptionAlbedo = 1.0 - parameters.scatteringAlbedo.x;
    float scatteringAlbedo = parameters.scatteringAlbedo.x;
    float PA = absorptionAlbedo * parameters.extinction.x;
    float PS = scatteringAlbedo * parameters.extinction.x;

    float transmittance = 1.0;
    float rr_factor = 1.0;

#ifdef USE_ISOSURFACES
    float lastScalarSign, currentScalarSign;
    bool isFirstPoint = true;
#endif
#ifdef CLOSE_ISOSURFACES
    bool isFirstPointFromOutside = true;
#endif

    const vec3 EPSILON_VEC = vec3(1e-6);
    float tMinVal, tMaxVal;
    if (rayBoxIntersect(parameters.boxMin + EPSILON_VEC, parameters.boxMax - EPSILON_VEC, x, w, tMinVal, tMaxVal)) {
        vec3 boxDelta = parameters.boxMax - parameters.boxMin;
        vec3 superVoxelSize = parameters.superVoxelSize * boxDelta / parameters.gridResolution;

        x += w * tMinVal;
        vec3 startPoint = (x - parameters.boxMin) / boxDelta * parameters.gridResolution / parameters.superVoxelSize;
        ivec3 superVoxelIndex = ivec3(floor(startPoint));

        // We know that the first super voxel cannot be empty, as we start on a volume or surface event.
        ivec3 cachedSuperVoxelIndex = superVoxelIndex;
        bool isSuperVoxelEmpty = false;

        float targetThroughput = 0.1;

        // Loop over all super voxels along the ray.
        while (all(greaterThanEqual(superVoxelIndex, ivec3(0))) && all(lessThan(superVoxelIndex, parameters.superVoxelGridSize))) {
            vec3 minSuperVoxelPos = parameters.boxMin + superVoxelIndex * superVoxelSize;
            vec3 maxSuperVoxelPos = minSuperVoxelPos + superVoxelSize;

            float tMinSuperVoxel = 0.0, tMaxSuperVoxel = 0.0;
            rayBoxIntersect(minSuperVoxelPos, maxSuperVoxelPos, x, w, tMinSuperVoxel, tMaxSuperVoxel);
            float d_max = tMaxSuperVoxel - tMinSuperVoxel; // + 1e-7
            x += w * tMinSuperVoxel;

            if (cachedSuperVoxelIndex != superVoxelIndex) {
                isSuperVoxelEmpty = imageLoad(occupancyGridImage, superVoxelIndex).x == 0u;
                cachedSuperVoxelIndex = superVoxelIndex;
            }
            //isSuperVoxelEmpty = true;
            if (isSuperVoxelEmpty) {
                x += w * d_max;
            } else {
                while (true) {
                    float t = -log(max(0.0000000001, 1 - random())) / majorant;

                    if (t >= d_max) {
                        x = x + d_max * w;
                        break; // null collision, proceed to next super voxel
                    }

                    vec3 xNew = x + w * t;

#ifdef USE_TRANSFER_FUNCTION
                    vec4 densityEmission = sampleCloudDensityEmission(xNew);
                    float density = densityEmission.a;
#else
                    float density = sampleCloud(xNew);
#endif

#ifdef USE_ISOSURFACES
                    const int isoSubdivs = 2;
                    bool foundHit = false;
                    for (int subdiv = 0; subdiv < isoSubdivs; subdiv++) {
                        vec3 x0 = mix(x, xNew, float(subdiv) / float(isoSubdivs));
                        vec3 x1 = mix(x, xNew, float(subdiv + 1) / float(isoSubdivs));
                        float scalarValue = sampleCloudIso(x1);

                        currentScalarSign = sign(scalarValue - parameters.isoValue);
                        if (isFirstPoint) {
                            isFirstPoint = false;
                            lastScalarSign = currentScalarSign;
                        }

                        if (lastScalarSign != currentScalarSign) {
                            refineIsoSurfaceHit(x1, x0, currentScalarSign);
                            x = x1;
#define USE_TRANSMITTANCE_DELTA_TRACKING
#if defined(ISOSURFACE_USE_TF) && defined(USE_TRANSFER_FUNCTION)
                            float opacity = 1.0 - sampleIsoOpacityTF(x);
                            if (opacity < 1e-4) {
                                return 0;
                            }
#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
                            if (random() > opacity) {
                                return 0;
                            }
#else
                            transmittance *= opacity;
#endif
#endif
                            isFirstPoint = true;
                            break;
                        }
                    }
#endif

                    x = xNew;
                    d_max -= t;

                    float sigma_a = PA * density;
                    float sigma_s = PS * density;
                    float sigma_n = majorant - parameters.extinction.x * density;

                    float Pa = sigma_a / majorant;
                    float Ps = sigma_s / majorant;
                    float Pn = sigma_n / majorant;

#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
                    if (random() > Pn) {
                        return 0;
                    }
#else
                    transmittance *= Pn;
#endif
                }
            }

            vec3 cellCenter = (minSuperVoxelPos + maxSuperVoxelPos) * 0.5;
            vec3 mov = x + w * 0.00001 - cellCenter;
            vec3 smov = sign(mov);
            mov *= smov;

            ivec3 dims = ivec3(mov.x >= mov.y && mov.x >= mov.z, mov.y >= mov.x && mov.y >= mov.z, mov.z >= mov.x && mov.z >= mov.y);
            superVoxelIndex += dims * ivec3(smov);
        }
    }

    return transmittance * rr_factor;
}
#endif


#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
float calculateTransmittanceDistance(vec3 x, vec3 w, float maxDist) {
    float majorant = parameters.extinction.x;
    float absorptionAlbedo = 1.0 - parameters.scatteringAlbedo.x;
    float scatteringAlbedo = parameters.scatteringAlbedo.x;
    float PA = absorptionAlbedo * parameters.extinction.x;
    float PS = scatteringAlbedo * parameters.extinction.x;

    float transmittance = 1.0;
    float rr_factor = 1.0;

#ifdef USE_ISOSURFACES
    float lastScalarSign, currentScalarSign;
    bool isFirstPoint = true;
#endif
#ifdef CLOSE_ISOSURFACES
    bool isFirstPointFromOutside = true;
#endif

    float tMin, tMax;
    float currDist = 0.0;
    if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
        x += w * tMin;
        currDist += tMin;
        float d = tMax - tMin;

        float targetThroughput = 0.1;

        while (true) {
            float t = -log(max(0.0000000001, 1 - random())) / majorant;
            currDist += t;

            if (t > d || currDist > maxDist) {
                break;
            }

            /*if (transmittance * rr_factor < targetThroughput) {
                float rr_survive_prob = (transmittance * rr_factor) / targetThroughput;
                if (random() > rr_survive_prob) {
                    return 0;
                }else {
                    rr_factor /= rr_survive_prob;
                }
            }*/

            vec3 xNew = x + w * t;

#ifdef USE_TRANSFER_FUNCTION
            vec4 densityEmission = sampleCloudDensityEmission(xNew);
            float density = densityEmission.a;
#else
            float density = sampleCloud(xNew);
#endif

#ifdef USE_ISOSURFACES
            //#if defined(ISOSURFACE_TYPE_DENSITY) && !defined(USE_TRANSFER_FUNCTION)
            //            float scalarValue = density;
            //#else
            //            float scalarValue = sampleCloudIso(xNew);
            //#endif
            const int isoSubdivs = 2;
            bool foundHit = false;
            for (int subdiv = 0; subdiv < isoSubdivs; subdiv++) {
                vec3 x0 = mix(x, xNew, float(subdiv) / float(isoSubdivs));
                vec3 x1 = mix(x, xNew, float(subdiv + 1) / float(isoSubdivs));
                float scalarValue = sampleCloudIso(x1);

                currentScalarSign = sign(scalarValue - parameters.isoValue);
                if (isFirstPoint) {
                    isFirstPoint = false;
                    lastScalarSign = currentScalarSign;
                }

                if (lastScalarSign != currentScalarSign) {
                    refineIsoSurfaceHit(x1, x0, currentScalarSign);
                    x = x1;
#define USE_TRANSMITTANCE_DELTA_TRACKING
#if defined(ISOSURFACE_USE_TF) && defined(USE_TRANSFER_FUNCTION)
                    float opacity = 1.0 - sampleIsoOpacityTF(x);
                    if (opacity < 1e-4) {
                        return 0;
                    }
#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
                    if (random() > opacity) {
                        return 0;
                    }
#else
                    transmittance *= opacity;
#endif
#endif
                    isFirstPoint = true;
                    break;
                }
            }
#endif

            x = xNew;

            float sigma_a = PA * density;
            float sigma_s = PS * density;
            float sigma_n = majorant - parameters.extinction.x * density;

            float Pa = sigma_a / majorant;
            float Ps = sigma_s / majorant;
            float Pn = sigma_n / majorant;

#ifdef USE_TRANSMITTANCE_DELTA_TRACKING
            if (random() > Pn) {
                return 0;
            }
#else
            transmittance *= Pn;
#endif

            d -= t;
        }
    }
    return transmittance * rr_factor;
}
#endif

#endif // USE_SHADOW_MAJORANT_GRID

#endif
