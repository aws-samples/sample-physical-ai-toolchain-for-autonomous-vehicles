/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Modified by Amazon.com, Inc. or its affiliates (Physical AI Toolchain for Autonomous Vehicles on AWS): ported from TensorRT Edge-LLM v0.11.1
 * examples/multimodal/action_inference.cpp (tag commit 8f69f6578590ef8ea9942ad99887792bf176de8e). Changes: a
 * stdin/stdout request loop instead of the input and output files (the engines load once; each stdin line is one
 * request object in action_inference's --input-file format with exactly one entry in "requests", and each answer is
 * one stdout line with the response object action_inference writes for it, or {"error": ...}); a first stdout line
 * {"ready": true, "tensorrt": ..., "sm": ...}; everything the runtime prints goes to stderr; --noise-seed must be a
 * whole number in 0..2147483647, checked before any engine loads; the --input-file, --output-file, --checkpoint-dir,
 * profiling, warmup, dump and override options are removed. The request parser and the response fields are
 * upstream's. See scripts/alpamayo_export/NOTICE and docs/design/alpamayo-export.md D7.
 */

#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/inputLimits.h"
#include "common/trtUtils.h"
#include "profileFormatter.h"
#include "runtime/llmInferenceRuntime.h"
#include "runtime/llmRuntimeUtils.h"
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <getopt.h>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace trt_edgellm;
using Json = nlohmann::json;

// Enum for command line option IDs (using traditional enum for C library compatibility)
enum ActionLoopOptionId : int
{
    HELP = 900,
    ENGINE_DIR = 902,
    MULTIMODAL_ENGINE_DIR = 903,
    DEBUG = 905,
    NOISE_SEED = 912
};

struct ActionLoopArgs
{
    bool help{false};
    std::string engineDir;
    std::string multimodalEngineDir{""};
    bool debug{false};
    int32_t noiseSeed{5};
};

void printUsage(char const* programName)
{
    std::cerr << "Usage: " << programName
              << " [--help] --engine-dir=<path> --multimodal-engine-dir=<path> [--noise-seed=<0..2147483647>] [--debug]"
              << std::endl;
    std::cerr << "Alpamayo VLM + action expert inference as a stdin/stdout loop (no Eagle speculative decoding)."
              << std::endl;
    std::cerr << "The first stdout line is {\"ready\": true, ...}; then each stdin line is one request object in "
                 "action_inference's input format with exactly one entry in \"requests\", answered by one stdout line. "
                 "Logs go to stderr; EOF ends the loop."
              << std::endl;
    std::cerr << "Options:" << std::endl;
    std::cerr << "  --help                   Display this help message" << std::endl;
    std::cerr << "  --engine-dir             Path to LLM engine directory" << std::endl;
    std::cerr << "  --multimodal-engine-dir  Path to multimodal engine directory (required): visual/, action/, etc."
              << std::endl;
    std::cerr << "  --debug                  Enable debug logging" << std::endl;
    std::cerr << "  --noise-seed             Random seed for action diffusion initial noise trajectory (default: 5)"
              << std::endl;
}

//! A whole number in 0..2147483647 (the seed of the diffusion noise generator), nothing else.
bool parseNoiseSeed(char const* text, int32_t& seed)
{
    std::string const value{text == nullptr ? "" : text};
    if (value.empty() || value.size() > 10
        || !std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
    {
        return false;
    }
    long long const parsed = std::stoll(value);
    if (parsed > static_cast<long long>(std::numeric_limits<int32_t>::max()))
    {
        return false;
    }
    seed = static_cast<int32_t>(parsed);
    return true;
}

bool parseActionLoopArgs(ActionLoopArgs& args, int argc, char* argv[])
{
    static struct option loopOptions[] = {{"help", no_argument, 0, ActionLoopOptionId::HELP},
        {"engine-dir", required_argument, 0, ActionLoopOptionId::ENGINE_DIR},
        {"multimodal-engine-dir", required_argument, 0, ActionLoopOptionId::MULTIMODAL_ENGINE_DIR},
        {"debug", no_argument, 0, ActionLoopOptionId::DEBUG},
        {"noise-seed", required_argument, 0, ActionLoopOptionId::NOISE_SEED}, {0, 0, 0, 0}};

    int opt;
    while ((opt = getopt_long(argc, argv, "", loopOptions, nullptr)) != -1)
    {
        switch (opt)
        {
        case ActionLoopOptionId::HELP: args.help = true; return true;
        case ActionLoopOptionId::ENGINE_DIR: args.engineDir = optarg; break;
        case ActionLoopOptionId::MULTIMODAL_ENGINE_DIR: args.multimodalEngineDir = optarg; break;
        case ActionLoopOptionId::DEBUG: args.debug = true; break;
        case ActionLoopOptionId::NOISE_SEED:
            if (!parseNoiseSeed(optarg, args.noiseSeed))
            {
                LOG_ERROR("Invalid noiseSeed value: %s (a whole number in 0..2147483647)", optarg);
                return false;
            }
            break;
        default: return false;
        }
    }
    if (optind != argc)
    {
        LOG_ERROR("ERROR: unexpected argument: %s", argv[optind]);
        return false;
    }

    if (args.engineDir.empty())
    {
        LOG_ERROR("ERROR: --engine-dir is required");
        return false;
    }
    LOG_INFO("args.engineDir: %s", args.engineDir.c_str());
    if (args.multimodalEngineDir.empty())
    {
        LOG_ERROR("ERROR: --multimodal-engine-dir is required");
        return false;
    }
    LOG_INFO("args.multimodalEngineDir: %s", args.multimodalEngineDir.c_str());

    if (args.debug)
    {
        gLogger.setLevel(nvinfer1::ILogger::Severity::kVERBOSE);
    }
    else
    {
        gLogger.setLevel(nvinfer1::ILogger::Severity::kINFO);
    }

    return true;
}

// Upstream's parseInputFile with the parsed JSON object as its input instead of a file path; the body is unchanged.
std::pair<std::unordered_map<std::string, std::string>, std::vector<rt::LLMGenerationRequest>> parseInputJson(
    Json const& inputData, int32_t batchSizeOverride = -1, int64_t maxGenerateLengthOverride = -1)
{
    std::vector<rt::LLMGenerationRequest> batchedRequests;

    // Extract global parameters
    int batchSize = (batchSizeOverride != -1) ? batchSizeOverride : inputData.value("batch_size", 1);
    check::check(batchSize > 0, format::fmtstr("Invalid batch_size value: %d (must be positive)", batchSize));

    // Enforce input limits (defined in cpp/common/inputLimits.h) to prevent DoS attacks and
    // excessive resource consumption. Requests exceeding these bounds are rejected early.
    // The actual engine-specific limit will be checked after the runtime is fully initialized.
    check::check(batchSize <= limits::security::kReasonableMaxBatchSize,
        format::fmtstr("Input rejected: batch_size %d exceeds limit %d. Limit defined in %s.", batchSize,
            limits::security::kReasonableMaxBatchSize, limits::kInputLimitsLocation));

    float temperature = inputData.value("temperature", 1.0f);
    float topP = inputData.value("top_p", 0.8f);
    int64_t topK = inputData.value("top_k", 50);
    // Default to 128 (config.tokens_per_future_traj) from
    // https://huggingface.co/nvidia/Alpamayo-R1-10B/blob/main/config.json#L64
    int64_t maxGenerateLength
        = (maxGenerateLengthOverride != -1) ? maxGenerateLengthOverride : inputData.value("max_generate_length", 128);
    check::check(maxGenerateLength > 0,
        format::fmtstr(
            "Invalid max_generate_length value: %lld (must be positive)", static_cast<long long>(maxGenerateLength)));

    // Read apply_chat_template flag (defaults to true)
    bool applyChatTemplate = inputData.value("apply_chat_template", true);

    // Read add_generation_prompt flag (defaults to true)
    bool addGenerationPrompt = inputData.value("add_generation_prompt", true);

    // Read enable_thinking flag (defaults to false)
    bool enableThinking = inputData.value("enable_thinking", false);

    std::unordered_map<std::string, std::string> loraWeightsMap;
    if (inputData.contains("available_lora_weights") && inputData["available_lora_weights"].is_object())
    {
        auto const& availableLoraWeights = inputData["available_lora_weights"];
        for (auto const& [loraName, loraPath] : availableLoraWeights.items())
        {
            check::check(loraPath.is_string(), "LoRA weight path for '" + loraName + "' must be a string");
            check::check(loraWeightsMap.find(loraName) == loraWeightsMap.end(),
                "Lora weights with name " + loraName + " already exists");
            loraWeightsMap[loraName] = loraPath.get<std::string>();
            LOG_INFO("Registered LoRA weights '%s' -> '%s'", loraName.c_str(), loraWeightsMap[loraName].c_str());
        }
    }

    // Parse requests and create batched requests
    if (inputData.contains("requests") && inputData["requests"].is_array())
    {
        auto& requestsArray = inputData["requests"];
        size_t numRequests = requestsArray.size();

        // Process requests in batches according to batchSize
        for (size_t startIdx = 0; startIdx < numRequests; startIdx += batchSize)
        {
            rt::LLMGenerationRequest batchRequest;
            batchRequest.temperature = temperature;
            batchRequest.topP = topP;
            batchRequest.topK = topK;
            batchRequest.maxGenerateLength = maxGenerateLength;
            batchRequest.applyChatTemplate = applyChatTemplate;
            batchRequest.addGenerationPrompt = addGenerationPrompt;
            batchRequest.enableThinking = enableThinking;

            // Track LoRA weights for validation
            std::string batchLoraWeightsName = "";
            bool firstInBatch = true;

            // Add requests to this batch (up to batchSize requests)
            size_t endIdx = std::min(startIdx + batchSize, numRequests);
            for (size_t requestIdx = startIdx; requestIdx < endIdx; ++requestIdx)
            {
                auto const& requestItem = requestsArray[requestIdx];

                // Each request must be an object with "messages" key
                check::check(requestItem.is_object(), "Each request must be an object with 'messages' key");

                // These are request level property but currently we don't support the mechanism to group requests
                // manually in the input file. Thus, we adopt simply philosophy that we enable the property for all
                // requests in the batch if any request has set the property.
                bool saveSystemPromptKVCache = requestItem.value("save_system_prompt_kv_cache", false);
                if (saveSystemPromptKVCache)
                {
                    batchRequest.saveSystemPromptKVCache = true;
                }
                bool disableSpecDecode = requestItem.value("disable_spec_decode", false);
                if (disableSpecDecode)
                {
                    batchRequest.disableSpecDecode = true;
                }

                check::check(requestItem.contains("messages") && requestItem["messages"].is_array(),
                    "Each request object must contain a 'messages' array");

                auto const& messagesArray = requestItem["messages"];

                // Get per-conversation LoRA name if present
                std::string requestLoraName = "";
                if (requestItem.contains("lora_name") && !requestItem["lora_name"].is_null())
                {
                    requestLoraName = requestItem["lora_name"].get<std::string>();

                    // Validate that the LoRA name exists in available_lora_weights
                    check::check(
                        requestLoraName.empty() || loraWeightsMap.find(requestLoraName) != loraWeightsMap.end(),
                        "LoRA name '" + requestLoraName + "' not found in available_lora_weights");
                }

                // Validate that all requests in this batch use the same LoRA weights
                if (firstInBatch)
                {
                    batchLoraWeightsName = requestLoraName;
                    firstInBatch = false;
                }
                else
                {
                    check::check(requestLoraName == batchLoraWeightsName,
                        "Different LoRA weights within the same batch are not supported");
                }

                // Parse messages into structured format
                std::vector<rt::Message> chatMessages;
                std::vector<rt::imageUtils::ImageData> imageBuffers;
                std::optional<std::vector<rt::PastTrajectoryPoint>> requestPastTrajectory;

                // Enforce message count limits
                check::check(messagesArray.size() <= limits::security::kMaxMessagesPerRequest,
                    format::fmtstr(
                        "Input rejected: too many messages in request %zu: %zu (max: %zu). Limit defined in %s.",
                        requestIdx, messagesArray.size(), limits::security::kMaxMessagesPerRequest,
                        limits::kInputLimitsLocation));

                for (auto const& messageJson : messagesArray)
                {
                    check::check(messageJson.contains("role") && messageJson.contains("content"),
                        "Each message must have 'role' and 'content' fields");

                    rt::Message chatMsg;
                    chatMsg.role = messageJson["role"].get<std::string>();

                    auto const& contentJson = messageJson["content"];

                    // Support both string (simple text) and array (multimodal) formats
                    if (contentJson.is_string())
                    {
                        // Simple string format - treat as text content
                        std::string const& contentStr = contentJson.get<std::string>();

                        // Enforce content size limits
                        check::check(contentStr.size() <= limits::security::kMaxMessageContentSizeBytes,
                            format::fmtstr(
                                "Input rejected: message content too large in request %zu: %zu bytes (max: %zu). "
                                "Limit defined in %s.",
                                requestIdx, contentStr.size(), limits::security::kMaxMessageContentSizeBytes,
                                limits::kInputLimitsLocation));

                        rt::Message::MessageContent msgContent;
                        msgContent.type = "text";
                        msgContent.content = contentStr;
                        chatMsg.contents.push_back(msgContent);
                    }
                    else if (contentJson.is_array())
                    {
                        // Array format - supports multimodal content
                        // Enforce content item limits
                        check::check(contentJson.size() <= limits::security::kMaxContentItemsPerMessage,
                            format::fmtstr("Input rejected: too many content items in message %zu: %zu (max: %zu). "
                                           "Limit defined in %s.",
                                requestIdx, contentJson.size(), limits::security::kMaxContentItemsPerMessage,
                                limits::kInputLimitsLocation));

                        for (auto const& contentItemJson : contentJson)
                        {
                            check::check(
                                contentItemJson.contains("type"), "Each content item must have a 'type' field");

                            rt::Message::MessageContent msgContent;
                            msgContent.type = contentItemJson["type"].get<std::string>();

                            // Based on type, extract the appropriate field
                            if (msgContent.type == "text")
                            {
                                std::string const& textContent = contentItemJson["text"].get<std::string>();

                                // Enforce content size limits
                                check::check(textContent.size() <= limits::security::kMaxMessageContentSizeBytes,
                                    format::fmtstr(
                                        "Input rejected: message content too large in request %zu: %zu bytes "
                                        "(max: %zu). Limit defined in %s.",
                                        requestIdx, textContent.size(), limits::security::kMaxMessageContentSizeBytes,
                                        limits::kInputLimitsLocation));

                                msgContent.content = textContent;
                            }
                            else if (msgContent.type == "image")
                            {
                                msgContent.content = contentItemJson["image"].get<std::string>();
                                // TODO: Need to consider multi-turn conversation, and whether to load all images.
                                auto image = rt::imageUtils::loadRgbImageFromFile(msgContent.content);
                                if (image.buffer != nullptr)
                                {
                                    image.doResize = contentItemJson.value("do_resize", true);
                                    imageBuffers.push_back(std::move(image));
                                }
                            }
                            else if (msgContent.type == "trajectory")
                            {
                                check::check(
                                    contentItemJson.contains("trajectory") && contentItemJson["trajectory"].is_array(),
                                    "Content type 'trajectory' must have a 'trajectory' array of [x,y,z] points");
                                std::vector<rt::PastTrajectoryPoint> traj;
                                for (auto const& pt : contentItemJson["trajectory"])
                                {
                                    check::check(pt.is_array() && pt.size() == 3,
                                        "Each trajectory point must be a length-3 array [x, y, z]");
                                    traj.emplace_back(pt[0].get<float>(), pt[1].get<float>(), pt[2].get<float>());
                                }
                                requestPastTrajectory = std::move(traj);
                            }
                            else
                            {
                                throw std::runtime_error(
                                    format::fmtstr("Alpamayo action content type must be 'text', 'image', or "
                                                   "'trajectory', but got: %s",
                                        msgContent.type.c_str()));
                            }

                            chatMsg.contents.push_back(msgContent);
                        }
                    }
                    else
                    {
                        throw std::runtime_error("Message content must be a string or an array");
                    }

                    chatMessages.push_back(chatMsg);
                }

                // Create prompt structure with structured messages
                rt::LLMGenerationRequest::Request request;
                request.messages = std::move(chatMessages);
                request.imageBuffers = std::move(imageBuffers);
                request.pastTrajectory = std::move(requestPastTrajectory);
                batchRequest.requests.push_back(std::move(request));
            }

            // Set the LoRA weights name for this batch (all requests in this batch use the same LoRA weights)
            if (!batchLoraWeightsName.empty())
            {
                batchRequest.loraWeightsName = batchLoraWeightsName;
            }

            batchedRequests.push_back(std::move(batchRequest));
        }
    }
    else
    {
        throw std::runtime_error("'requests' array not found in input file");
    }

    return std::make_pair(std::move(loraWeightsMap), std::move(batchedRequests));
}

// Upstream's response object for one entry of a batched request (the body of action_inference's output loop for a
// request that succeeded), unchanged.
Json responseToJson(rt::LLMGenerationRequest const& request, rt::LLMGenerationResponse const& response,
    size_t batchIdx, size_t flatRequestIdx)
{
    nlohmann::json responseJson;
    std::string outputText = response.outputTexts[batchIdx];
    // Validate UTF-8 for output text (inputs are always valid)
    // If invalid UTF-8 detected, error message is returned and original text is logged
    responseJson["output_text"] = sanitizeUtf8ForJson(outputText);
    responseJson["request_idx"] = flatRequestIdx;
    responseJson["batch_idx"] = batchIdx;
    // Store messages for reference
    nlohmann::json messagesJson = nlohmann::json::array();
    for (auto const& msg : request.requests[batchIdx].messages)
    {
        nlohmann::json msgJson;
        msgJson["role"] = msg.role;
        msgJson["content"] = nlohmann::json::array();
        for (auto const& content : msg.contents)
        {
            nlohmann::json contentJson;
            contentJson["type"] = content.type;
            if (content.type == "text")
            {
                contentJson["text"] = content.content;
            }
            else if (content.type == "image")
            {
                contentJson["image"] = content.content;
            }
            else if (content.type == "video")
            {
                contentJson["video"] = content.content;
            }
            else if (content.type == "trajectory")
            {
                auto const& pastOpt = request.requests[batchIdx].pastTrajectory;
                if (pastOpt.has_value() && !pastOpt->empty())
                {
                    nlohmann::json trajArr = nlohmann::json::array();
                    for (auto const& pt : *pastOpt)
                    {
                        trajArr.push_back(nlohmann::json::array({std::get<0>(pt), std::get<1>(pt), std::get<2>(pt)}));
                    }
                    contentJson["trajectory"] = std::move(trajArr);
                }
            }
            msgJson["content"].push_back(contentJson);
        }
        messagesJson.push_back(msgJson);
    }
    responseJson["messages"] = messagesJson;
    // Store formatted prompts for reference
    responseJson["formatted_system_prompt"] = request.formattedRequests[batchIdx].formattedSystemPrompt;
    responseJson["formatted_complete_request"] = request.formattedRequests[batchIdx].formattedCompleteRequest;
    // Add output trajectory (action expert waypoints) when present
    if (batchIdx < response.outputTrajectories.size() && !response.outputTrajectories[batchIdx].empty())
    {
        nlohmann::json trajectoryJson = nlohmann::json::array();
        for (auto const& pt : response.outputTrajectories[batchIdx])
        {
            trajectoryJson.push_back(nlohmann::json::array({pt.first, pt.second}));
        }
        responseJson["output_trajectory"] = trajectoryJson;
    }
    return responseJson;
}

//! One protocol line: the object as compact JSON (invalid UTF-8 replaced), a newline, flushed.
bool writeLine(FILE* out, Json const& value)
{
    std::string const line = value.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n";
    return std::fwrite(line.data(), 1, line.size(), out) == line.size() && std::fflush(out) == 0;
}

Json errorJson(std::string const& message)
{
    return Json{{"error", message}};
}

int main(int argc, char* argv[])
{
    // The protocol writes to a private copy of the original stdout; fd 1 then points to stderr, so that everything the
    // runtime and TensorRT print (the logger writes INFO to std::cout) reaches the log and never a protocol line.
    int const protocolFd = dup(STDOUT_FILENO);
    if (protocolFd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
    {
        std::cerr << "pai_action_loop: cannot set up the protocol stream" << std::endl;
        return EXIT_FAILURE;
    }
    FILE* protocol = fdopen(protocolFd, "w");
    if (protocol == nullptr)
    {
        std::cerr << "pai_action_loop: cannot open the protocol stream" << std::endl;
        return EXIT_FAILURE;
    }

    ActionLoopArgs args;
    if (!parseActionLoopArgs(args, argc, argv))
    {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    if (args.help)
    {
        printUsage(argv[0]);
        return EXIT_SUCCESS;
    }

    auto pluginHandles = loadEdgellmPluginLib();
    if (!pluginHandles)
    {
        LOG_ERROR("Failed to load the TensorRT Edge-LLM plugin library (EDGELLM_PLUGIN_PATH)");
        return EXIT_FAILURE;
    }

    // Create runtime (engines load once for the whole loop)
    std::unordered_map<std::string, std::string> const loraWeightsMap;
    std::unique_ptr<rt::LLMInferenceRuntime> llmInferenceRuntime{nullptr};
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    try
    {
        llmInferenceRuntime = std::make_unique<rt::LLMInferenceRuntime>(
            args.engineDir, args.multimodalEngineDir, loraWeightsMap, stream, rt::ContextCacheConfig{});
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Failed to initialize LLMInferenceRuntime: %s", e.what());
        return EXIT_FAILURE;
    }
    if (!llmInferenceRuntime->captureDecodingCUDAGraph(stream))
    {
        LOG_WARNING("Failed to capture CUDA graph for decoding usage, proceeding with normal engine execution.");
    }
    LOG_INFO("Using noise seed %d for action diffusion trajectory", args.noiseSeed);
    llmInferenceRuntime->setActionNoiseSeed(args.noiseSeed);

    // Ready: the TensorRT library actually loaded (getInferLibVersion: major * 10000 + minor * 100 + patch), the
    // TensorRT headers it was built with, and the GPU's SM (major * 10 + minor)
    int32_t const trtVersion = getInferLibVersion();
    std::string const trtLoaded = std::to_string(trtVersion / 10000) + "." + std::to_string((trtVersion / 100) % 100)
        + "." + std::to_string(trtVersion % 100);
    std::string const trtHeaders = std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "."
        + std::to_string(NV_TENSORRT_PATCH);
    Json const ready{{"ready", true}, {"tensorrt", trtLoaded}, {"tensorrt_headers", trtHeaders},
        {"sm", getSMVersion()}, {"noise_seed", args.noiseSeed}};
    if (!writeLine(protocol, ready))
    {
        LOG_ERROR("Cannot write the ready line");
        return EXIT_FAILURE;
    }

    std::string const errorMessage = "TensorRT Edge LLM cannot handle this request. Fails.";
    size_t flatRequestIdx = 0;
    std::string line;
    while (std::getline(std::cin, line))
    {
        if (line.empty())
        {
            continue;
        }
        Json answer;
        try
        {
            Json inputData = Json::parse(line);
            check::check(inputData.is_object(), "Each request line must be a JSON object");
            check::check(inputData.contains("requests") && inputData["requests"].is_array()
                    && inputData["requests"].size() == 1,
                "Each request line must have exactly one entry in 'requests'");
            check::check(!inputData.contains("available_lora_weights"),
                "available_lora_weights is not accepted: the engines load once, without LoRA weights");
            auto [lineLora, batchedRequests] = parseInputJson(inputData);
            check::check(lineLora.empty() && batchedRequests.size() == 1 && batchedRequests[0].requests.size() == 1,
                "Each request line must hold one request");
            auto& request = batchedRequests[0];
            rt::LLMGenerationResponse response;
            bool const requestStatus = llmInferenceRuntime->handleRequest(request, response, stream);
            if (requestStatus && !response.outputTexts.empty())
            {
                answer = responseToJson(request, response, 0, flatRequestIdx);
            }
            else
            {
                LOG_ERROR("*** FAILED *** Request %zu failed to process!", flatRequestIdx);
                answer = errorJson(errorMessage);
            }
        }
        catch (std::exception const& e)
        {
            LOG_ERROR("Request %zu rejected: %s", flatRequestIdx, e.what());
            answer = errorJson(std::string{"request rejected: "} + e.what());
        }
        ++flatRequestIdx;
        if (!writeLine(protocol, answer))
        {
            LOG_ERROR("Cannot write the answer to request %zu", flatRequestIdx - 1);
            return EXIT_FAILURE;
        }
    }

    LOG_INFO("Input closed after %zu request(s)", flatRequestIdx);
    std::fclose(protocol);
    return EXIT_SUCCESS;
}
