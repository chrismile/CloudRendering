/**
 * MIT License
 *
 * Copyright (c) 2021-2022, Christoph Neuhauser, Timm Knörle, Ludwig Leonard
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

/**
 * For more details on spectral delta tracking, please refer to:
 * P. Kutz, R. Habel, Y. K. Li, and J. Novák. Spectral and decomposition tracking for rendering heterogeneous volumes.
 * ACM Trans. Graph., 36(4), Jul. 2017.
 */
#ifdef USE_NEXT_EVENT_TRACKING_SPECTRAL
vec3 nextEventTrackingSpectral(vec3 x, vec3 w, inout ScatterEvent firstEvent, bool onlyFirstEvent) {
    float majorant = maxComponent(parameters.extinction);

    vec3 weights = vec3(1, 1, 1);
#ifdef USE_ISOSURFACES
    float lastScalarSign, currentScalarSign;
    bool isFirstPoint = true;
#endif
#ifdef CLOSE_ISOSURFACES
    bool isFirstPointFromOutside = true;
#endif

#if !defined(USE_TRANSFER_FUNCTION) || !defined(USE_TRANSFER_FUNCTION_SCATTERING_ALBEDO)
    vec3 absorptionAlbedo = vec3(1, 1, 1) - parameters.scatteringAlbedo;
    vec3 scatteringAlbedo = parameters.scatteringAlbedo;
    float PA = maxComponent(absorptionAlbedo * parameters.extinction);
    float PS = maxComponent(scatteringAlbedo * parameters.extinction);
#endif

    vec3 color = vec3(0);
    float bw_phase = 1.;

    int i = 0;
    float tMin, tMax;
    if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
        x += w * tMin;
        float d = tMax - tMin;
        while (true) {
#ifdef USE_ISOSURFACES
            i++;
            if (i == 1000) {
                return vec3(0.0, 0.0, 0.0);
            }
#endif

            float t = -log(max(0.0000000001, 1 - random()))/majorant;

            if (t > d) {
                break;
            }

            vec3 xNew = x + w * t;

#ifdef USE_TRANSFER_FUNCTION
            vec4 densityEmission = sampleCloudDensityEmission(xNew);
            float density = densityEmission.a;
#ifdef USE_TRANSFER_FUNCTION_SCATTERING_ALBEDO
            vec3 scatteringAlbedo = mix(parameters.scatteringAlbedo, densityEmission.rgb, parameters.tfScatteringAlbedoStrength);
            vec3 absorptionAlbedo = vec3(1) - scatteringAlbedo;
            float PA = maxComponent(absorptionAlbedo * parameters.extinction);
            float PS = maxComponent(scatteringAlbedo * parameters.extinction);
#endif
#else
            float density = sampleCloud(xNew);
#endif

#include "CheckIsosurfaceHit.glsl"

            x = xNew;

            vec3 sigma_a = absorptionAlbedo * parameters.extinction * density;
            vec3 sigma_s = scatteringAlbedo * parameters.extinction * density;
            vec3 sigma_n = vec3(majorant) - parameters.extinction * density;

#if defined(MAX_BASED_PROBABILITY)
            float Pa = maxComponent(sigma_a);
            float Ps = maxComponent(sigma_s);
            float Pn = maxComponent(sigma_n);
#elif defined(AVG_BASED_PROBABILITY)
            float Pa = avgComponent(sigma_a);
            float Ps = avgComponent(sigma_s);
            float Pn = avgComponent(sigma_n);
#else // Path history average-based probability
            float Pa = avgComponent(sigma_a * weights);
            float Ps = avgComponent(sigma_s * weights);
            float Pn = avgComponent(sigma_n * weights);
#endif
            float C = Pa + Ps + Pn;
            Pa /= C;
            Ps /= C;
            Pn /= C;

            float xi = random();

            if (xi < Pa) {
                if (!firstEvent.hasValue) {
                    firstEvent.x = x;
                    firstEvent.pdf_x = 0; // TODO
                    firstEvent.w = vec3(0.);
                    firstEvent.pdf_w = 0;
                    firstEvent.hasValue = true;
                    firstEvent.density = density * maxComponent(parameters.extinction);
                    firstEvent.depth = tMax - d + t;
                }
                //return color;
#ifdef USE_EMISSION
                vec3 emission = sampleEmission(x);
#ifdef USE_ISOSURFACES
                return color + weights * emission;
#else
                return color + emission;
#endif
#else
#ifdef USE_TRANSFER_FUNCTION
#ifdef USE_ISOSURFACES
                return color + weights * densityEmission.rgb * parameters.emissionStrength;
#else
                return color + densityEmission.rgb * parameters.emissionStrength;
#endif
#endif
                return color; // weights * sigma_a / (majorant * Pa) * L_e; // 0 - No emission
#endif
            }

            if (xi < Pa + Ps) { // scattering event
                float pdf_w;
                vec3 next_w = importanceSamplePhase(parameters.phaseG, w, pdf_w);

                if (!firstEvent.hasValue) {
                    firstEvent.x = x;
                    firstEvent.pdf_x = 0; // TODO
                    firstEvent.w = next_w;
                    firstEvent.pdf_w = pdf_w;
                    firstEvent.hasValue = true;
                    firstEvent.density = density * maxComponent(parameters.extinction);
                    firstEvent.depth = tMax - d + t;
                }
                if (onlyFirstEvent){
                    return vec3(0);
                }

                float pdfLightNee; // only used for skybox.
                vec3 dirLightNee;
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                // We are sampling the environment map or headlight with 50/50 chance.
                bool isSamplingHeadlight = (parameters.isEnvMapBlack != 0u) ? true : (random() > 0.5);
                float lightProbabilityFactor = parameters.isEnvMapBlack != 0u ? 1.0 : 2.0;
                float lightDistance = 0.0;
                uint lightIdx = 0;
                if (isSamplingHeadlight) {
                    dirLightNee = getHeadlightDirection(x, lightIdx, lightProbabilityFactor, lightDistance);
                } else {
#endif
                    dirLightNee = importanceSampleSkybox(pdfLightNee);
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                }
#endif

                float pdf_nee_phase = evaluatePhase(parameters.phaseG, w, dirLightNee);
                w = next_w;

                weights *= sigma_s / (majorant * Ps);

#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                vec3 commonFactor = (lightProbabilityFactor * pdf_nee_phase) * min(weights, vec3(100000, 100000, 100000));
                if (isSamplingHeadlight) {
                    color +=
                            commonFactor * calculateTransmittanceDistance(x, dirLightNee, lightDistance)
                            * sampleHeadlight(x, lightIdx);
                } else {
                    color +=
                            commonFactor / pdfLightNee * calculateTransmittance(x, dirLightNee)
                            * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
                }
#else
                // Normal NEE.
                color +=
                        (pdf_nee_phase / pdfLightNee * calculateTransmittance(x, dirLightNee))
                        * min(weights, vec3(100000, 100000, 100000)) * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
#endif

                if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
                    x += w*tMin;
                    d = tMax - tMin;
                }
            } else {
                d -= t;
                weights *= sigma_n / (majorant * Pn);
            }
#if !defined(MAX_BASED_PROBABILITY) && !defined(AVG_BASED_PROBABILITY)
            weights = min(weights, vec3(100.0, 100.0, 100.0));
#endif
        }
    }

    if (!firstEvent.hasValue){
        color += bw_phase * min(weights, vec3(100000, 100000, 100000)) * (sampleSkybox(w) + sampleLight(w));
    }
    return color;
}
#endif

#ifdef USE_NEXT_EVENT_TRACKING

#if defined(USE_SHADOW_MAJORANT_GRID) && !defined(USE_ISOSURFACES)

/*
 * Next event tracking whose path steps use local step sizes.
 *
 * The estimator is the one of the function further below (delta tracking: draw a tentative collision, look up the
 * density there, then absorb, scatter or go on; at every scattering event one shadow ray to a light). The only change
 * is the bound that sets the step size and the collision probabilities of the path: instead of the bound of the whole
 * volume it is the bound of the block the tentative collision lies in (majorantGridImage, the table that the shadow
 * rays use since they got local step sizes, see NeeTransmittance.glsl).
 *
 * Why the picture stays the same: with a bound b(x) that is nowhere below the density, tentative collisions arrive with
 * the rate extinction * b(x) and are taken as real with the probability density(x) / b(x). Real collisions then arrive
 * with the rate extinction * density(x), whatever b is (thinning of a Poisson process), and a real collision is an
 * absorption with the probability 1 - albedo in both versions. So the place and the kind of the next real collision have
 * the same probability law as before, and with them every sample: same average, same noise per sample.
 *
 * Unlike for the shadow rays, the bound must hold in every block here, not only in the blocks with bound zero: a density
 * above the bound would be treated as if it were equal to the bound. ComputeMajorantGrid.glsl explains why the table is
 * a bound for every lookup of a block (rim of one voxel, largest opacity of the transfer function over the block's
 * value range). Blocks with the bound zero are crossed without a lookup, because every lookup there returns zero.
 *
 * How the code is laid out: one loop, and every pass of it does one small thing for the ray that is walked at the
 * moment: one tentative collision, or one step to the next block (3D DDA, as in calculateTransmittanceLocal). That ray
 * is a straight piece of the path or, after a scattering event, the shadow ray of that event; the path goes on when its
 * shadow ray is finished. The shadow ray is the estimator of calculateTransmittanceLocal, written into this loop
 * (ratio tracking: the transmittance is multiplied by 1 - density / bound at every tentative collision).
 * The reason for the single loop is the graphics card: it runs neighboring pixels in lockstep, and with loops inside
 * loops every pixel waits until the inner loop of the slowest neighbor has ended.
 *
 * The optical depth up to the next tentative collision, tau, is drawn once and used up block by block, which samples a
 * piecewise constant collision rate exactly.
 */
vec3 nextEventTracking(vec3 x, vec3 w, inout ScatterEvent firstEvent, bool onlyFirstEvent) {
    const float absorptionAlbedo = 1.0 - parameters.scatteringAlbedo.x;
    const float scatteringAlbedo = parameters.scatteringAlbedo.x;
    const float PS = scatteringAlbedo * parameters.extinction.x;

    vec3 color = vec3(0.);
    float pdf_x = 1;

    const vec3 boxDelta = parameters.boxMax - parameters.boxMin;
    const vec3 blocksPerGrid = vec3(textureSize(gridImage, 0)) / float(SHADOW_MAJORANT_BLOCK_SIZE);
    const ivec3 numBlocks = imageSize(majorantGridImage);
    // A ray crosses at most numBlocks.x + numBlocks.y + numBlocks.z blocks; the limit is only a guard against a ray
    // with invalid numbers.
    const int maxNumBlocks = numBlocks.x + numBlocks.y + numBlocks.z + 2;

    // The ray that is walked at the moment: position(t) = rayOrigin + rayDir * t, from the entry into the box to tEnd.
    // While a shadow ray is walked, x and w hold the start and the direction of the next straight piece of the path.
    vec3 rayOrigin = x;
    vec3 rayDir = w;
    bool isShadowRay = false;
    bool needsSetup = true;
    float maxDist = 3.0e38; // A shadow ray to a lamp ends at the lamp.
    float t = 0.0;
    float tEnd = 0.0;
    // Walk through the blocks: current block, and per axis the direction of the walk, the ray parameter at which the
    // next block begins and the distance between two block borders.
    ivec3 blockIdx = ivec3(0);
    ivec3 blockStep = ivec3(0);
    vec3 tNext = vec3(0.0);
    vec3 tDelta = vec3(0.0);
    int blockCount = 0;
    // Optical depth, measured with the local bounds, up to the next tentative collision; expMinusTau is the
    // probability to get that far (only used for pdf_x).
    float expMinusTau = 1.0;
    float tau = 0.0;
    // Shadow ray: the transmittance collected so far, and the light that arrives if nothing is in the way.
    float transmittance = 1.0;
    vec3 lightColor = vec3(0.0);

    while (true) {
        bool isRayDone = false;

        if (needsSetup) {
            needsSetup = false;
            float tMin, tMax;
            if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, rayOrigin, rayDir, tMin, tMax)) {
                t = tMin;
                tEnd = min(tMax, maxDist);
                isRayDone = tEnd <= tMin;

                // The ray in block coordinates of the table: blockPosition(t) = blockOrigin + blockDir * t.
                const vec3 blockOrigin = boxToGridCoord((rayOrigin - parameters.boxMin) / boxDelta) * blocksPerGrid;
                const vec3 blockDir = boxToGridDir(rayDir / boxDelta) * blocksPerGrid;
                blockIdx = clamp(ivec3(floor(blockOrigin + blockDir * t)), ivec3(0), numBlocks - ivec3(1));
                const bvec3 isParallel = lessThan(abs(blockDir), vec3(1e-12));
                const vec3 invBlockDir = vec3(1.0) / mix(blockDir, vec3(1.0), isParallel);
                blockStep = mix(ivec3(sign(blockDir)), ivec3(0), isParallel);
                tDelta = abs(invBlockDir);
                tNext = mix(
                        (vec3(blockIdx) + step(vec3(0.0), blockDir) - blockOrigin) * invBlockDir, vec3(3.0e38),
                        isParallel);
                blockCount = 0;

                expMinusTau = max(0.0000000001, 1 - random());
                tau = -log(expMinusTau);
            } else {
                // The ray has no part inside the volume. For a piece of the path after a scattering event this happens
                // only by rounding (event on the border of the box or on the clip plane).
                isRayDone = true;
            }
        }

        if (!isRayDone) {
            const float tExit = min(min(tNext.x, tNext.y), min(tNext.z, tEnd));
            const float densityBound = imageLoad(majorantGridImage, blockIdx).x;
            const float majorant = parameters.extinction.x * densityBound;
            // A bound of zero means that every lookup in this block returns zero: no collision is possible.
            const bool canCollide = majorant > 0.0 && majorant < 3.0e38;
            const float tCollision = canCollide ? t + tau / majorant : 3.0e38;

            if (tCollision < tExit) {
                // A tentative collision in this block.
                t = tCollision;
                const vec3 xNew = rayOrigin + rayDir * t;

#ifdef USE_TRANSFER_FUNCTION
                vec4 densityEmission = sampleCloudDensityEmission(xNew);
                float density = densityEmission.a;
#else
                float density = sampleCloud(xNew);
#endif

                if (isShadowRay) {
                    transmittance *= 1.0 - density / densityBound;
                    if (transmittance == 0.0) {
                        isRayDone = true; // All further factors are finite, so the product stays zero.
                    } else {
                        expMinusTau = max(0.0000000001, 1 - random());
                        tau = -log(expMinusTau);
                    }
                } else {
                    // The same probabilities as in the function below, with the local bound in place of 1.
                    float sigma_s = PS * density;
                    float Pa = absorptionAlbedo * density / densityBound;
                    float Pn = 1.0 - density / densityBound;

                    float xi = random();

                    if (xi < Pa) {
                        if (!firstEvent.hasValue) {
                            firstEvent.x = xNew;
                            firstEvent.pdf_x = sigma_s * pdf_x;
                            firstEvent.w = w;
                            firstEvent.pdf_w = 0;
                            firstEvent.hasValue = true;
                            firstEvent.density = density * maxComponent(parameters.extinction);
                            firstEvent.depth = t;
                        }
#ifdef USE_EMISSION
                        vec3 emission = sampleEmission(xNew);
                        return color + emission;
#else
#ifdef USE_TRANSFER_FUNCTION
                        return color + parameters.emissionStrength * densityEmission.rgb;
#endif
                        return color; // 0 - No emission
#endif
                    }

                    if (xi < 1 - Pn) { // scattering event
                        float pdf_w;
                        vec3 next_w = importanceSamplePhase(parameters.phaseG, w, pdf_w);

                        if (!firstEvent.hasValue) {
                            firstEvent.x = xNew;
                            firstEvent.pdf_x = sigma_s * pdf_x;
                            firstEvent.w = next_w;
                            firstEvent.pdf_w = pdf_w;
                            firstEvent.hasValue = true;
                            firstEvent.density = density * maxComponent(parameters.extinction);
                            firstEvent.depth = t;
                        }
                        if (onlyFirstEvent) {
                            return vec3(0);
                        }

                        float pdfLightNee; // only used for skybox.
                        vec3 dirLightNee;
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                        // We are sampling the environment map or headlight with 50/50 chance.
                        bool isSamplingHeadlight = (parameters.isEnvMapBlack != 0u) ? true : (random() > 0.5);
                        float lightProbabilityFactor = parameters.isEnvMapBlack != 0u ? 1.0 : 2.0;
                        float lightDistance = 0.0;
                        uint lightIdx = 0;
                        if (isSamplingHeadlight) {
                            dirLightNee = getHeadlightDirection(xNew, lightIdx, lightProbabilityFactor, lightDistance);
                        } else {
#endif
                            dirLightNee = importanceSampleSkybox(pdfLightNee);
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                        }
#endif

                        float pdf_nee_phase = evaluatePhase(parameters.phaseG, w, dirLightNee);

                        // The light that this event receives if nothing is in the way; the shadow ray that is walked
                        // next finds out how much of it arrives.
                        maxDist = 3.0e38;
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                        float commonFactor = lightProbabilityFactor * pdf_nee_phase;
                        if (isSamplingHeadlight) {
                            lightColor = commonFactor * sampleHeadlight(xNew, lightIdx);
                            maxDist = lightDistance;
                        } else {
                            lightColor =
                                    (commonFactor / pdfLightNee)
                                    * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
                        }
#else
                        // Normal NEE.
                        lightColor =
                                (pdf_nee_phase / pdfLightNee) * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
#endif

                        pdf_x *= expMinusTau * majorant * (density / densityBound);

                        // The next straight piece of the path starts here; first its shadow ray is walked.
                        x = xNew;
                        w = next_w;
                        rayOrigin = xNew;
                        rayDir = dirLightNee;
                        isShadowRay = true;
                        transmittance = 1.0;
                        needsSetup = true;
                    } else {
                        // No real collision: the path goes on.
                        pdf_x *= expMinusTau * majorant * Pn;
                        expMinusTau = max(0.0000000001, 1 - random());
                        tau = -log(expMinusTau);
                    }
                }
            } else {
                // No further tentative collision in this block: use up its part of tau and go to the next block.
                if (canCollide) {
                    tau = max(tau - max(tExit - t, 0.0) * majorant, 0.0);
                }
                if (tExit >= tEnd) {
                    isRayDone = true;
                } else {
                    t = max(t, tExit);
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
                    blockCount++;
                    if (any(lessThan(blockIdx, ivec3(0))) || any(greaterThanEqual(blockIdx, numBlocks))
                            || blockCount > maxNumBlocks) {
                        isRayDone = true;
                    }
                }
            }
        }

        if (isRayDone) {
            if (!isShadowRay) {
                break; // The path has left the volume.
            }
            // The shadow ray is finished: add its light and go on with the path.
            color += transmittance * lightColor;
            isShadowRay = false;
            rayOrigin = x;
            rayDir = w;
            maxDist = 3.0e38;
            needsSetup = true;
        }
    }

    if (!firstEvent.hasValue) {
        color += sampleSkybox(w) + sampleLight(w);
    }
    return color;
}

#else // !defined(USE_SHADOW_MAJORANT_GRID) || defined(USE_ISOSURFACES)

vec3 nextEventTracking(vec3 x, vec3 w, inout ScatterEvent firstEvent, bool onlyFirstEvent) {
    float majorant = parameters.extinction.x;
    float absorptionAlbedo = 1.0 - parameters.scatteringAlbedo.x;
    float scatteringAlbedo = parameters.scatteringAlbedo.x;
    float PA = absorptionAlbedo * parameters.extinction.x;
    float PS = scatteringAlbedo * parameters.extinction.x;

#ifdef USE_ISOSURFACES
    vec3 weights = vec3(1, 1, 1);
    float lastScalarSign, currentScalarSign;
    bool isFirstPoint = true;
#endif
#ifdef CLOSE_ISOSURFACES
    bool isFirstPointFromOutside = true;
#endif

    vec3 color = vec3(0.);

    int i = 0;
    float tMin, tMax;
    if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
        x += w * tMin;
        float d = tMax - tMin;
        float pdf_x = 1;

        while (true) {
#ifdef USE_ISOSURFACES
            i++;
            if (i == 1000) {
                return vec3(0.0, 0.0, 0.0);
            }
#endif

            float t = -log(max(0.0000000001, 1 - random()))/majorant;

            if (t > d) {
                break;
            }

            vec3 xNew = x + w * t;

#ifdef USE_TRANSFER_FUNCTION
            vec4 densityEmission = sampleCloudDensityEmission(xNew);
            float density = densityEmission.a;
#else
            float density = sampleCloud(xNew);
#endif

#include "CheckIsosurfaceHit.glsl"

            x = xNew;

            float sigma_a = PA * density;
            float sigma_s = PS * density;
            float sigma_n = majorant - parameters.extinction.x * density;

            float Pa = sigma_a / majorant;
            float Ps = sigma_s / majorant;
            float Pn = sigma_n / majorant;

            float xi = random();

            if (xi < Pa) {
                if (!firstEvent.hasValue) {
                    firstEvent.x = x;
                    firstEvent.pdf_x = sigma_s * pdf_x;
                    firstEvent.w = w;
                    firstEvent.pdf_w = 0;
                    firstEvent.hasValue = true;
                    firstEvent.density = density * maxComponent(parameters.extinction);
                    firstEvent.depth = tMax - d + t;
                }
#ifdef USE_EMISSION
                vec3 emission = sampleEmission(x);
#ifdef USE_ISOSURFACES
                return color + weights * emission;
#else
                return color + emission;
#endif
#else
#ifdef USE_TRANSFER_FUNCTION
#ifdef USE_ISOSURFACES
                return color + weights * parameters.emissionStrength * densityEmission.rgb;
#else
                return color + parameters.emissionStrength * densityEmission.rgb;
#endif
#endif
                return color; // weights * sigma_a / (majorant * Pa) * L_e; // 0 - No emission
#endif
            }

            if (xi < 1 - Pn)// scattering event
            {
                float pdf_w;
                vec3 next_w = importanceSamplePhase(parameters.phaseG, w, pdf_w);

                if (!firstEvent.hasValue) {
                    firstEvent.x = x;
                    firstEvent.pdf_x = sigma_s * pdf_x;
                    firstEvent.w = next_w;
                    firstEvent.pdf_w = pdf_w;
                    firstEvent.hasValue = true;
                    firstEvent.density = density * maxComponent(parameters.extinction);
                    firstEvent.depth = tMax - d + t;
                }
                if (onlyFirstEvent){
                    return vec3(0);
                }

                float pdfLightNee; // only used for skybox.
                vec3 dirLightNee;
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                // We are sampling the environment map or headlight with 50/50 chance.
                bool isSamplingHeadlight = (parameters.isEnvMapBlack != 0u) ? true : (random() > 0.5);
                float lightProbabilityFactor = parameters.isEnvMapBlack != 0u ? 1.0 : 2.0;
                float lightDistance = 0.0;
                uint lightIdx = 0;
                if (isSamplingHeadlight) {
                    dirLightNee = getHeadlightDirection(x, lightIdx, lightProbabilityFactor, lightDistance);
                } else {
#endif
                    dirLightNee = importanceSampleSkybox(pdfLightNee);
#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                }
#endif

                float pdf_nee_phase = evaluatePhase(parameters.phaseG, w, dirLightNee);
                w = next_w;

#if defined(USE_HEADLIGHT) || NUM_LIGHTS > 0
                float commonFactor = lightProbabilityFactor * pdf_nee_phase;
                vec3 colorNew;
                if (isSamplingHeadlight) {
                    colorNew =
                            (commonFactor * calculateTransmittanceDistance(x, dirLightNee, lightDistance))
                            * sampleHeadlight(x, lightIdx);
                } else {
                    colorNew =
                            (commonFactor / pdfLightNee * calculateTransmittance(x, dirLightNee))
                            * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
                }
#else
                // Normal NEE.
                vec3 colorNew =
                        (pdf_nee_phase / pdfLightNee * calculateTransmittance(x, dirLightNee))
                        * (sampleSkybox(dirLightNee) + sampleLight(dirLightNee));
#endif

#ifdef USE_ISOSURFACES
                colorNew *= weights;
#endif
                color += colorNew;
                pdf_x *= exp(-majorant * t) * majorant * density;

                if (rayBoxIntersect(parameters.boxMin, parameters.boxMax, x, w, tMin, tMax)) {
                    x += w*tMin;
                    d = tMax - tMin;
                }
            } else {
                pdf_x *= exp(-majorant * t) * majorant * (1 - density);
                d -= t;
            }
        }
    }

    if (!firstEvent.hasValue){
        color += sampleSkybox(w) + sampleLight(w);
    }
    return color;
}

#endif // USE_SHADOW_MAJORANT_GRID

#endif
