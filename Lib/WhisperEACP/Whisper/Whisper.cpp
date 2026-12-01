#include "Whisper.h"

#include <WhisperEACP/Model/ModelIO.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace WSP
{
using eacp::GPU::Buffer;
using eacp::GPU::BufferRange;
using eacp::GPU::BufferUsage;
using eacp::GPU::CommandBuffer;
using eacp::GPU::ComputePass;
using eacp::GPU::Device;
using eacp::GPU::DispatchOrder;

namespace
{
constexpr auto configFile = "config.json";
constexpr auto preprocessorFile = "preprocessor_config.json";
constexpr auto weightsFileName = "model.safetensors";
constexpr auto tokenizerFile = "tokenizer.json";

constexpr int floatBytes(int elementCount)
{
    return elementCount * (int) sizeof(float);
}

bool hasFile(const std::filesystem::path& directory, std::string_view name)
{
    auto error = std::error_code {};
    return std::filesystem::is_regular_file(directory / name, error);
}

std::filesystem::path requireFile(const std::filesystem::path& directory,
                                  std::string_view name)
{
    if (!hasFile(directory, name))
        throw ModelError {"the model directory " + directory.string() + " has no "
                          + std::string {name}};

    return directory / name;
}

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

#if EACP_HAS_COREML
eacp::ML::ComputeUnits toCoreMLUnits(EncoderComputeUnits units)
{
    switch (units)
    {
        case EncoderComputeUnits::all:
            return eacp::ML::ComputeUnits::all;
        case EncoderComputeUnits::cpuAndGPU:
            return eacp::ML::ComputeUnits::cpuAndGPU;
        case EncoderComputeUnits::cpu:
            return eacp::ML::ComputeUnits::cpu;
        case EncoderComputeUnits::cpuAndNeuralEngine:
            break;
    }

    return eacp::ML::ComputeUnits::cpuAndNeuralEngine;
}

std::string nameOfUnits(CoreMLComputeUnits units)
{
    switch (units)
    {
        case CoreMLComputeUnits::all:
            return "all";
        case CoreMLComputeUnits::cpuAndGPU:
            return "cpuAndGPU";
        case CoreMLComputeUnits::cpu:
            return "cpu";
        case CoreMLComputeUnits::cpuAndNeuralEngine:
            break;
    }

    return "cpuAndNeuralEngine";
}
#endif
} // namespace

bool coreMLRunsEnumeratedShapesOnTheCpu()
{
#if EACP_HAS_COREML
    return eacp::ML::enumeratedShapesRunOnTheCpu();
#else
    return true;
#endif
}

bool coreMLIsCpuOnly(CoreMLComputeUnits units)
{
#if EACP_HAS_COREML
    return eacp::ML::isCpuOnly(toCoreMLUnits(units));
#else
    return units == CoreMLComputeUnits::cpu;
#endif
}

bool enumeratedShapesTrap(CoreMLComputeUnits units, const CoreMLPlatform& platform)
{
    return enumeratedShapesTrap(platform.enumeratedShapesRunOnTheCpu(),
                                platform.isCpuOnly(units));
}

void Whisper::load(const std::filesystem::path& modelDirectory)
{
    modelConfig = ModelConfig::fromFile(requireFile(modelDirectory, configFile));
    preprocessor =
        PreprocessorConfig::fromFile(requireFile(modelDirectory, preprocessorFile));
    vocabulary.emplace(
        Tokenizer::fromFile(requireFile(modelDirectory, tokenizerFile)));
    weightsFile.emplace(
        SafeTensors::fromFile(requireFile(modelDirectory, weightsFileName)));

    buildGenerationConfig();
}

// The same four parses as above, in the same order, so a set of bytes missing
// what a directory would have been missing fails the same way and says so with
// the same message.
void Whisper::load(const ModelFiles& files)
{
    modelConfig = ModelConfig::fromJson(ModelIO::textOf(files.config));
    preprocessor =
        PreprocessorConfig::fromJson(ModelIO::textOf(files.preprocessorConfig));
    vocabulary.emplace(Tokenizer::fromJsonText(ModelIO::textOf(files.tokenizer)));
    weightsFile.emplace(SafeTensors::fromView(files.weights));

    buildGenerationConfig();
}

void Whisper::buildGenerationConfig()
{
    buildPrompt();
    buildSuppressionMasks();

    maximumTokenCount = modelConfig.maxTargetPositions - promptTokens.size();
}

const Tokenizer& Whisper::tokenizer() const
{
    requireLoaded();
    return *vocabulary;
}

void Whisper::requireLoaded() const
{
    if (!isLoaded())
        throw ModelError {"this Whisper has not loaded a model yet"};
}

void Whisper::requirePrepared() const
{
    if (!isPrepared())
        throw ModelError {"this Whisper has not been prepared on a device yet"};
}

// The front-end's shapes are compiled in — MelShape is written against
// Audio/Format.h, which is the contract Whisper was trained under rather than a
// choice — so a repo whose own preprocessing disagrees is refused here rather
// than dispatched at a stride that is off by a factor. tiny.en and base.en pass;
// large-v3, with 128 mel bins, is exactly what this catches.
void Whisper::requireWhisperShapes() const
{
    if (modelConfig.melBins != melBands)
        throw ModelError {"this model wants " + std::to_string(modelConfig.melBins)
                          + " mel bins and the front-end is built for "
                          + std::to_string(melBands)};

    if (modelConfig.encoderInputFrames() != windowFrames)
        throw ModelError {"this model wants "
                          + std::to_string(modelConfig.encoderInputFrames())
                          + " mel frames and the front-end produces "
                          + std::to_string(windowFrames)};

    if (preprocessor.melBins != melBands
        || preprocessor.melFilterColumns() != spectrumBins)
        throw ModelError {"preprocessor_config.json publishes a "
                          + std::to_string(preprocessor.melBins) + " x "
                          + std::to_string(preprocessor.melFilterColumns())
                          + " filterbank and the front-end binds "
                          + std::to_string(melBands) + " x "
                          + std::to_string(spectrumBins)};
}

// The English-only prompt. `<|startoftranscript|>` is config.json's
// decoder_start_token_id where the file carries one, because that is the field
// HF's generate reads; `<|notimestamps|>` has no field of its own — it is the
// second half of the one forced_decoder_ids entry, [[1, 50362]] — so it comes
// from the vocabulary, which is where its id is actually written down.
void Whisper::buildPrompt()
{
    const auto& specials = vocabulary->specials();

    const auto start = modelConfig.decoderStartToken != ModelConfig::noToken
                           ? modelConfig.decoderStartToken
                           : specials.startOfTranscript;

    if (start == invalidTokenId)
        throw ModelError {"neither config.json nor tokenizer.json names "
                          "<|startoftranscript|>"};

    if (specials.noTimestamps == invalidTokenId)
        throw ModelError {"tokenizer.json names no <|notimestamps|> token"};

    promptTokens.clear();
    promptTokens.add(start);
    promptTokens.add(specials.noTimestamps);
}

void Whisper::buildSuppressionMasks()
{
    const auto vocabularySize = modelConfig.vocabularySize;

    const auto mark = [vocabularySize](Vector<float>& mask, const Vector<int>& ids)
    {
        for (auto id: ids)
        {
            if (id < 0 || id >= vocabularySize)
                throw ModelError {"config.json suppresses token "
                                  + std::to_string(id)
                                  + ", which is outside the vocabulary"};

            mask[id] = 1.0f;
        }
    };

    laterStepSuppression.clear();
    laterStepSuppression.resize(vocabularySize);

    for (auto index = 0; index < vocabularySize; ++index)
        laterStepSuppression[index] = 0.0f;

    mark(laterStepSuppression, modelConfig.suppressedTokens);

    firstStepSuppression = laterStepSuppression;
    mark(firstStepSuppression, modelConfig.initiallySuppressedTokens);
}

void Whisper::setMaximumTokens(int count)
{
    if (count <= 0)
        throw ModelError {"a transcript has to be allowed at least one token"};

    maximumTokenCount = count;
}

void Whisper::setPacksWeights(bool shouldPack)
{
    packedWeights = shouldPack;
}

void Whisper::setEncoderBackend(EncoderBackend backend)
{
    if (isPrepared())
        throw std::logic_error {"the encoder backend is chosen before prepare(), "
                                "which builds the encoder for it"};

    requireSupportedEncoder(backend, chosenComputeUnits);
    chosenEncoderBackend = backend;
}

bool Whisper::supportsEncoderBackend(EncoderBackend backend,
                                     EncoderComputeUnits units,
                                     const CoreMLPlatform& platform)
{
    return encoderBackendRefusal(backend, units, platform).empty();
}

std::string
    Whisper::encoderBackendRefusal(EncoderBackend backend,
                                   [[maybe_unused]] EncoderComputeUnits units,
                                   [[maybe_unused]] const CoreMLPlatform& platform)
{
    if (!isOnCoreML(backend))
        return {};

#if EACP_HAS_COREML
    if (!eacp::ML::isSupported() || !eacp::ML::supportsSpecification(8))
        return "this OS does not load the encoder's Core ML program, which needs "
               "macOS 14 or iOS 17";

    if (enumeratedShapesTrap(units, platform))
        return "Core ML would run the encoder, whose input shapes are "
               "enumerated, on the CPU alone under "
               + nameOfUnits(units)
               + ", which traps before macOS 27; choose units that reach the "
                 "GPU or the Neural Engine";

    return {};
#else
    return "this build has no Core ML";
#endif
}

void Whisper::setEncoderComputeUnits(EncoderComputeUnits units)
{
    if (isPrepared())
        throw std::logic_error {"the encoder's compute units are chosen before "
                                "prepare(), which compiles the encoder for them"};

    requireSupportedEncoder(chosenEncoderBackend, units);
    chosenComputeUnits = units;
}

void Whisper::setCoreMLPlatform(CoreMLPlatform replacement)
{
    platform = std::move(replacement);
}

void Whisper::setCoreMLCacheDirectory(const eacp::FilePath& directory)
{
    if (isPrepared())
        throw std::logic_error {"the Core ML cache directory is chosen before "
                                "prepare(), which compiles the models into it"};

    cacheDirectory = directory;
}

void Whisper::setEncoderCacheDirectory(const eacp::FilePath& directory)
{
    setCoreMLCacheDirectory(directory);
}

void Whisper::setDecoderBackend(DecoderBackend backend)
{
    if (isPrepared())
        throw std::logic_error {"the decoder backend is chosen before prepare(), "
                                "which builds the decoder for it"};

    chosenDecoderBackend = backend;
}

bool Whisper::supportsDecoderBackend(DecoderBackend backend)
{
    if (backend == DecoderBackend::kernels)
        return true;

#if EACP_HAS_COREML
    return eacp::ML::isSupported() && eacp::ML::supportsSpecification(8);
#else
    return false;
#endif
}

void Whisper::setDecoderComputeUnits(DecoderComputeUnits units)
{
    if (isPrepared())
        throw std::logic_error {"the decoder's compute units are chosen before "
                                "prepare(), which compiles the decoder for them"};

    chosenDecoderUnits = units;
}

void Whisper::requireRunnableDecoder(DecoderBackend backend) const
{
    if (!supportsDecoderBackend(backend))
        throw ModelError {"this Whisper was asked to run its decoder on Core ML, "
                          "which this build or this machine cannot do"};
}

void Whisper::requireRunnableEncoder() const
{
    requireRunnableEncoder(chosenEncoderBackend);
}

void Whisper::requireRunnableEncoder(EncoderBackend backend) const
{
    requireAudioContextForBackend(backend, audioContextPositions);
    requireSupportedEncoder(backend, chosenComputeUnits);
}

void Whisper::requireSupportedEncoder(EncoderBackend backend,
                                      EncoderComputeUnits units) const
{
    const auto refusal = encoderBackendRefusal(backend, units, platform);

    if (!refusal.empty())
        throw ModelError {"this Whisper cannot run its encoder on Core ML: "
                          + refusal};
}

void Whisper::requireAudioContextForBackend(EncoderBackend backend,
                                            int positions) const
{
    if (!isOnCoreML(backend) || positions == 0
        || isEnumeratedAudioContext(positions))
        return;

    throw ModelError {
        "the Core ML encoder is compiled for "
        + std::to_string(enumeratedAudioContextCount)
        + " audio contexts, the multiples of " + std::to_string(audioContextTile)
        + " from " + std::to_string(audioContextFloor) + " and "
        + std::to_string(encoderPositions) + ", or zero for the whole window, and "
        + std::to_string(positions) + " is not one of them"};
}

void Whisper::setAudioContext(int positions)
{
    if (positions < 0 || positions > encoderPositions)
        throw ModelError {"an audio context is between 1 and "
                          + std::to_string(encoderPositions)
                          + " encoder positions, or zero for the whole window, "
                            "and this one is "
                          + std::to_string(positions)};

    requireAudioContextForBackend(chosenEncoderBackend, positions);
    requireIdle();

    audioContextPositions = positions;
}

void Whisper::requireNoRunInFlight() const
{
    if (runInFlight)
        throw std::logic_error {"this Whisper has a transcribeAsync run in flight, "
                                "and runs one at a time"};
}

void Whisper::requireNoSwitchInFlight() const
{
    if (switchInFlight || decoderSwitchInFlight)
        throw std::logic_error {"this Whisper is switching a backend, and does "
                                "nothing else until the switch settles"};
}

void Whisper::requireIdle() const
{
    requireNoRunInFlight();
    requireNoSwitchInFlight();
}

int Whisper::audioContextForSamples(int sampleCount, double marginSeconds)
{
    constexpr auto samplesPerPosition =
        hopSize * EncoderShape::secondConvolutionStride;

    const auto wanted = std::max(0, sampleCount) + samplesForSeconds(marginSeconds);
    const auto positions = (wanted + samplesPerPosition - 1) / samplesPerPosition;
    const auto tiles = (positions + audioContextTile - 1) / audioContextTile;

    return std::clamp(tiles * audioContextTile, audioContextFloor, encoderPositions);
}

void Whisper::prepare(Device& device)
{
    requireIdle();
    unprepare();

    requireLoaded();
    requireWhisperShapes();
    requireRunnableEncoder();
    requireRunnableDecoder(chosenDecoderBackend);

    gpu = &device;

    const auto usesCoreML = isOnCoreML(chosenEncoderBackend);
    const auto decodesOnCoreML = chosenDecoderBackend == DecoderBackend::coreML;
    const auto packing = weightPacking();

    encoder.emplace(
        EncoderShape::fromConfig(modelConfig, modelConfig.encoderInputFrames()));

    // First, since it is the one step here that can take seconds and the one
    // most likely to fail; a failure leaves this unprepared.
    if (usesCoreML)
    {
        encoderWeights.emplace(
            *weightsFile, encoder->shape(), packing, WeightPlacement::Host);
        prepareCoreMLEncoder();
    }

    const auto decoderShape =
        DecoderShape::fromConfig(modelConfig, encoder->shape().positions());

    if (decodesOnCoreML)
        prepareCoreMLDecoder(decoderShape);

    decoder.emplace(decoderShape);

    frontEnd.prepare(device);

    if (!usesCoreML)
        encoder->prepare(device);

    if (!decodesOnCoreML)
        decoder->prepare(device);

    selection.prepare(device, 1, decoder->shape().logitElementCount());

    if (!usesCoreML)
        encoderWeights.emplace(*weightsFile, encoder->shape(), packing);

    if (!decodesOnCoreML)
        decoderWeights.emplace(*weightsFile, decoder->shape(), packing);

    filterBank.emplace(preprocessor.makeMelFilterBuffer());

    paddedSamples.resize(windowSamples);
    promptIds.resize(promptTokens.size());

    for (auto index = 0; index < promptTokens.size(); ++index)
        promptIds[index] = (std::uint32_t) promptTokens[index];

    sampleBuffer.emplace(
        device.makeBuffer(floatBytes(windowSamples), BufferUsage::Storage));
    melBuffer.emplace(device.makeBuffer(
        floatBytes(frontEnd.shape().melElementCount()), BufferUsage::Storage));
    // Zeros to begin with: a Core ML decoder copies the whole window of rows
    // in, and masks the ones past the context, which a NaN would get through.
    auto noRows = Vector<float> {};
    noRows.resize(encoder->shape().elementCount(), 0.0f);
    encodedBuffer.emplace(device.makeBuffer(
        noRows.data(), floatBytes(noRows.size()), BufferUsage::Storage));

    // Sized for the prompt rather than for the window: the prompt is the only
    // step with more than one row, and a buffer covering all 448 positions of a
    // 51864-wide vocabulary would be 92 MB for two rows of use.
    logitBuffer.emplace(device.makeBuffer(
        floatBytes(promptTokens.size() * decoder->shape().logitElementCount()),
        BufferUsage::Storage));

    firstStepMaskBuffer.emplace(
        device.makeBuffer(firstStepSuppression.data(),
                          floatBytes(firstStepSuppression.size()),
                          BufferUsage::Storage));
    laterStepMaskBuffer.emplace(
        device.makeBuffer(laterStepSuppression.data(),
                          floatBytes(laterStepSuppression.size()),
                          BufferUsage::Storage));

    sequenceTokens.emplace(device.makeBuffer(
        (int) sizeof(std::uint32_t) * (decoder->shape().maxPositions + 1),
        BufferUsage::Storage));
}

void Whisper::prepare()
{
    prepare(Device::shared());
}

// Everything isPrepared() and the Core ML accessors read, so a prepare that
// fails part way cannot leave an earlier prepare's decoder beside no encoder.
void Whisper::unprepare()
{
    decoder.reset();
    encoder.reset();
    encoderWeights.reset();
    decoderWeights.reset();
    coreMLCacheHit = false;
    coreMLLoadSeconds = 0.0;
    coreMLDecoderCacheHit = false;
    coreMLDecoderLoadSeconds = 0.0;

#if EACP_HAS_COREML
    coreMLEncoder.reset();
    coreMLDecoder.reset();
#endif
}

// Zero-filled to the window, which is HF's own padding: WhisperFeatureExtractor
// pads to n_samples with zeros rather than reflecting, and the encoder's
// positional embedding is written against all 1500 positions whatever the
// utterance was. Under coreMLWithMel the Core ML encoder reads the padded
// window itself, and the GPU's copy would never be read.
void Whisper::uploadSamples(Span<const float> samples)
{
    for (auto index = 0; index < windowSamples; ++index)
        paddedSamples[index] = index < samples.size() ? samples[index] : 0.0f;

    if (chosenEncoderBackend != EncoderBackend::coreMLWithMel)
        sampleBuffer->update(paddedSamples.data(), floatBytes(windowSamples));
}

void Whisper::uploadPrompt()
{
    sequenceTokens->update(promptIds.data(),
                           (int) sizeof(std::uint32_t) * promptIds.size());
}

// The mel and the encoder, one command buffer and one pass. The pass is
// concurrent, which for a chain this dependent buys exactly one thing: the
// query, key and value projections of each layer read the same normalised rows
// and write three buffers of their own, so those three overlap. Every other
// boundary is a barrier the recording code spells out, and a barrier in a
// concurrent pass costs a little more than a serial pass's own ordering — so
// this is a win only because eight of some sixty boundaries disappear. On an
// M4 Max over the 30 s window it is 9.9 ms against 9.6 ms.
double Whisper::encodeAudio()
{
    if (isOnCoreML(chosenEncoderBackend))
        return encodeAudioOnCoreML();

    auto commands = gpu->makeCommandBuffer();

    {
        auto pass = commands.beginCompute({}, DispatchOrder::Concurrent);
        frontEnd.encode(pass, *sampleBuffer, *filterBank, *melBuffer);
        pass.barrier();
        encoder->encode(pass,
                        *melBuffer,
                        *encoderWeights,
                        *encodedBuffer,
                        audioContextPositions);
    }

    const auto start = Clock::now();
    commands.commit();

    return secondsSince(start);
}

// The mel in a command buffer of its own, waited on, then the prediction: the
// seam copy reads the mel after the GPU wrote it, and writes the rows the
// decoder's first step reads before that step is recorded. With the mel in
// the model, the samples go straight in.
double Whisper::encodeAudioOnCoreML()
{
#if EACP_HAS_COREML
    const auto start = Clock::now();
    const auto samples = Span<const float> {paddedSamples.data(), windowSamples};

    if (coreMLEncoder->includesMel())
    {
        if (rowsStayInCoreML())
            coreMLEncoder->encode(samples, encodedPositions());
        else
            coreMLEncoder->encode(samples, *encodedBuffer, encodedPositions());

        melSeconds = coreMLEncoder->lastMelPredictSeconds();
    }
    else
    {
        commitMel();

        if (rowsStayInCoreML())
            coreMLEncoder->encode(*melBuffer, encodedPositions());
        else
            coreMLEncoder->encode(*melBuffer, *encodedBuffer, encodedPositions());
    }

    predictSeconds = coreMLEncoder->lastPredictSeconds();

    return secondsSince(start);
#else
    throw std::logic_error {"this build has no Core ML encoder to run"};
#endif
}

void Whisper::commitMel()
{
    const auto start = Clock::now();
    auto commands = gpu->makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        frontEnd.encode(pass, *sampleBuffer, *filterBank, *melBuffer);
    }

    commands.commit();
    melSeconds = secondsSince(start);
}

int Whisper::encodedPositions() const
{
    return audioContextPositions == 0 ? encoder->shape().positions()
                                      : audioContextPositions;
}

#if EACP_HAS_COREML
namespace
{
std::string coreMLLoadFailure(const std::string& error)
{
    return "Core ML could not compile or load the encoder: " + error;
}
} // namespace
#endif

void Whisper::prepareCoreMLEncoder()
{
#if EACP_HAS_COREML
    auto candidate = makeCoreMLEncoder();
    const auto loaded = candidate->prepare(
        *encoderWeights, coreMLEncoderOptions(chosenEncoderBackend));

    if (!loaded.ok)
        throw ModelError {coreMLLoadFailure(loaded.error)};

    coreMLEncoder = std::move(candidate);
    coreMLCacheHit = coreMLEncoder->wasCacheHit();
    coreMLLoadSeconds = coreMLEncoder->lastLoadSeconds();
#else
    throw std::logic_error {"this build has no Core ML encoder to prepare"};
#endif
}

#if EACP_HAS_COREML
CoreMLEncoderOptions Whisper::coreMLEncoderOptions(EncoderBackend backend) const
{
    auto options = CoreMLEncoderOptions {};
    options.units = toCoreMLUnits(chosenComputeUnits);
    options.cacheDirectory = cacheDirectory;

    if (backend == EncoderBackend::coreMLWithMel)
        options.frontEnd =
            CoreMLFrontEnd {frontEnd.shape(), preprocessor.melFilters};

    return options;
}

std::unique_ptr<CoreMLEncoder> Whisper::makeCoreMLEncoder() const
{
    const auto contexts = enumeratedAudioContexts();

    return std::make_unique<CoreMLEncoder>(
        encoder->shape(), Span<const int> {contexts.data(), contexts.size()});
}

// The kernels' pipelines, scratch and device weights go, since under Core ML
// the kernel encoder is the shape and nothing more.
void Whisper::adoptCoreMLEncoder(std::unique_ptr<CoreMLEncoder> prepared,
                                 EncoderBackend backend)
{
    const auto shape = encoder->shape();
    encoder.emplace(shape);
    encoderWeights.reset();

    coreMLEncoder = std::move(prepared);
    coreMLCacheHit = coreMLEncoder->wasCacheHit();
    coreMLLoadSeconds = coreMLEncoder->lastLoadSeconds();
    chosenEncoderBackend = backend;
}
#endif

WeightPacking Whisper::weightPacking() const
{
    return packedWeights ? WeightPacking::ExactHalf : WeightPacking::Float;
}

void Whisper::switchEncoderBackend(EncoderBackend backend)
{
    requireIdle();

    if (!isPrepared())
    {
        setEncoderBackend(backend);
        return;
    }

    if (backend == chosenEncoderBackend)
        return;

    requireRunnableEncoder(backend);

    if (backend == EncoderBackend::kernels)
        switchEncoderToKernels();
    else
        switchEncoderToCoreML(backend);
}

// Core ML reads none of encoderWeights once it is loaded, so replacing them
// first cannot leave the Core ML encoder unable to run if the compile after it
// throws.
void Whisper::switchEncoderToKernels()
{
    encoderWeights.emplace(*weightsFile, encoder->shape(), weightPacking());
    encoder->prepare(*gpu);

#if EACP_HAS_COREML
    coreMLEncoder.reset();
#endif

    coreMLCacheHit = false;
    coreMLLoadSeconds = 0.0;
    chosenEncoderBackend = EncoderBackend::kernels;
}

void Whisper::switchEncoderToCoreML([[maybe_unused]] EncoderBackend backend)
{
#if EACP_HAS_COREML
    const auto hostWeights = EncoderWeights {
        *weightsFile, encoder->shape(), weightPacking(), WeightPlacement::Host};

    auto candidate = makeCoreMLEncoder();
    const auto loaded =
        candidate->prepare(hostWeights, coreMLEncoderOptions(backend));

    if (!loaded.ok)
        throw ModelError {coreMLLoadFailure(loaded.error)};

    adoptCoreMLEncoder(std::move(candidate), backend);
#else
    throw std::logic_error {"this build has no Core ML encoder to switch to"};
#endif
}

eacp::Threads::Async<void> Whisper::switchEncoderBackendAsync(EncoderBackend backend)
{
    const auto promise = eacp::Threads::AsyncPromise<void> {};

    if (!isPrepared() || !isOnCoreML(backend) || backend == chosenEncoderBackend)
    {
        switchEncoderBackend(backend);
        promise.resolve();
        return promise.get();
    }

    requireIdle();
    requireRunnableEncoder(backend);

#if EACP_HAS_COREML
    const auto hostWeights = EncoderWeights {
        *weightsFile, encoder->shape(), weightPacking(), WeightPlacement::Host};

    pendingCoreMLEncoder = makeCoreMLEncoder();

    auto loading = eacp::Threads::Async<eacp::ML::Result> {};

    try
    {
        loading = pendingCoreMLEncoder->prepareAsync(hostWeights,
                                                     coreMLEncoderOptions(backend));
    }
    catch (...)
    {
        pendingCoreMLEncoder.reset();
        throw;
    }

    switchInFlight = true;

    const auto loaded = [this, promise, backend](const eacp::ML::Result& result)
    {
        switchInFlight = false;

        if (!result.ok)
        {
            pendingCoreMLEncoder.reset();
            promise.reject(coreMLLoadFailure(result.error));
            return;
        }

        adoptCoreMLEncoder(std::move(pendingCoreMLEncoder), backend);
        promise.resolve();
    };

    const auto fail = [this, promise](const std::string& error)
    {
        switchInFlight = false;
        pendingCoreMLEncoder.reset();
        promise.reject(coreMLLoadFailure(error));
    };

    loading.then(loaded, fail);

    return promise.get();
#else
    throw std::logic_error {"this build has no Core ML encoder to switch to"};
#endif
}

#if EACP_HAS_COREML
namespace
{
std::string coreMLDecoderLoadFailure(const std::string& error)
{
    return "Core ML could not compile or load the decoder: " + error;
}
} // namespace
#endif

void Whisper::prepareCoreMLDecoder(const DecoderShape& shape)
{
#if EACP_HAS_COREML
    const auto hostWeights =
        DecoderWeights {*weightsFile, shape, weightPacking(), WeightPlacement::Host};

    auto candidate = std::make_unique<CoreMLDecoder>(shape);
    const auto loaded =
        candidate->prepare(hostWeights, coreMLDecoderOptions(chosenDecoderUnits));

    if (!loaded.ok)
        throw ModelError {coreMLDecoderLoadFailure(loaded.error)};

    adoptCoreMLDecoder(std::move(candidate), chosenDecoderUnits);
#else
    (void) shape;
    throw std::logic_error {"this build has no Core ML decoder to prepare"};
#endif
}

#if EACP_HAS_COREML
// On the engine the position's product and the argmax's reductions cost
// nothing a gather and reduce_argmax on the CPU do not, and the token's
// product does: it reads the whole 51864 x 384 table, 1.33 ms a step against
// 1.07 with the token gathered (Release, jfk.wav, plan.md). So the token is
// the one op of a step left on the CPU.
CoreMLDecoderOptions Whisper::coreMLDecoderOptions(DecoderComputeUnits units) const
{
    const auto onTheEngine = units == DecoderComputeUnits::cpuAndNeuralEngine;

    auto options = CoreMLDecoderOptions {};
    options.units = toCoreMLUnits(units);
    options.cacheDirectory = cacheDirectory;
    options.embedsTokenByProduct = false;
    options.embedsPositionByProduct = onTheEngine;
    options.selectsOnTheEngine = onTheEngine;
    options.promptLength = promptTokens.size();

    return options;
}

DecoderWeights Whisper::hostDecoderWeights() const
{
    return DecoderWeights {
        *weightsFile, decoder->shape(), weightPacking(), WeightPlacement::Host};
}

// The kernel decoder's caches, pipelines and device weights go, since under
// Core ML it is the shape and nothing more.
void Whisper::adoptCoreMLDecoder(std::unique_ptr<CoreMLDecoder> prepared,
                                 DecoderComputeUnits units)
{
    if (decoder)
        decoder.emplace(DecoderShape {decoder->shape()});

    decoderWeights.reset();

    coreMLDecoder = std::move(prepared);
    coreMLDecoderCacheHit = coreMLDecoder->wasCacheHit();
    coreMLDecoderLoadSeconds = coreMLDecoder->lastLoadSeconds();
    firstStepSuppressionRow = coreMLDecoder->makeSuppression(firstStepSuppression);
    laterStepSuppressionRow = coreMLDecoder->makeSuppression(laterStepSuppression);
    chosenDecoderBackend = DecoderBackend::coreML;
    chosenDecoderUnits = units;
}
#endif

bool Whisper::isDecoderAlready(DecoderBackend backend,
                               DecoderComputeUnits units) const
{
    return backend == chosenDecoderBackend
           && (backend == DecoderBackend::kernels || units == chosenDecoderUnits);
}

void Whisper::switchDecoderBackend(DecoderBackend backend)
{
    switchDecoderBackend(backend, chosenDecoderUnits);
}

void Whisper::switchDecoderBackend(DecoderBackend backend, DecoderComputeUnits units)
{
    requireIdle();

    if (!isPrepared())
    {
        chosenDecoderBackend = backend;
        chosenDecoderUnits = units;
        return;
    }

    if (isDecoderAlready(backend, units))
        return;

    requireRunnableDecoder(backend);

    if (backend == DecoderBackend::kernels)
        switchDecoderToKernels();
    else
        switchDecoderToCoreML(units);
}

// The device weights first, then the kernels' caches: Core ML reads neither,
// and is let go only once both are in place, so a throw on the way leaves it
// decoding.
void Whisper::switchDecoderToKernels()
{
    decoderWeights.emplace(*weightsFile, decoder->shape(), weightPacking());
    decoder->prepare(*gpu);

#if EACP_HAS_COREML
    coreMLDecoder.reset();
#endif

    coreMLDecoderCacheHit = false;
    coreMLDecoderLoadSeconds = 0.0;
    chosenDecoderBackend = DecoderBackend::kernels;
}

void Whisper::switchDecoderToCoreML(DecoderComputeUnits units)
{
#if EACP_HAS_COREML
    auto candidate = std::make_unique<CoreMLDecoder>(decoder->shape());
    const auto loaded =
        candidate->prepare(hostDecoderWeights(), coreMLDecoderOptions(units));

    if (!loaded.ok)
        throw ModelError {coreMLDecoderLoadFailure(loaded.error)};

    adoptCoreMLDecoder(std::move(candidate), units);
#else
    (void) units;
    throw std::logic_error {"this build has no Core ML decoder to switch to"};
#endif
}

eacp::Threads::Async<void> Whisper::switchDecoderBackendAsync(DecoderBackend backend)
{
    return switchDecoderBackendAsync(backend, chosenDecoderUnits);
}

eacp::Threads::Async<void>
    Whisper::switchDecoderBackendAsync(DecoderBackend backend,
                                       DecoderComputeUnits units)
{
    const auto promise = eacp::Threads::AsyncPromise<void> {};

    if (!isPrepared() || backend != DecoderBackend::coreML
        || isDecoderAlready(backend, units))
    {
        switchDecoderBackend(backend, units);
        promise.resolve();
        return promise.get();
    }

#if EACP_HAS_COREML
    requireIdle();
    requireRunnableDecoder(backend);

    pendingCoreMLDecoder = std::make_unique<CoreMLDecoder>(decoder->shape());

    auto loading = eacp::Threads::Async<eacp::ML::Result> {};

    try
    {
        loading = pendingCoreMLDecoder->prepareAsync(hostDecoderWeights(),
                                                     coreMLDecoderOptions(units));
    }
    catch (...)
    {
        pendingCoreMLDecoder.reset();
        throw;
    }

    decoderSwitchInFlight = true;

    const auto loaded = [this, promise, units](const eacp::ML::Result& result)
    {
        decoderSwitchInFlight = false;

        if (!result.ok)
        {
            pendingCoreMLDecoder.reset();
            promise.reject(coreMLDecoderLoadFailure(result.error));
            return;
        }

        adoptCoreMLDecoder(std::move(pendingCoreMLDecoder), units);
        promise.resolve();
    };

    const auto fail = [this, promise](const std::string& error)
    {
        decoderSwitchInFlight = false;
        pendingCoreMLDecoder.reset();
        promise.reject(coreMLDecoderLoadFailure(error));
    };

    loading.then(loaded, fail);

    return promise.get();
#else
    throw std::logic_error {"this build has no Core ML decoder to switch to"};
#endif
}

bool Whisper::rowsStayInCoreML() const
{
    return isOnCoreML(chosenEncoderBackend)
           && chosenDecoderBackend == DecoderBackend::coreML;
}

void Whisper::setNeuralEngineThroughout()
{
    if (!isPrepared())
        requireSupportedEncoder(EncoderBackend::coreMLWithMel,
                                EncoderComputeUnits::cpuAndNeuralEngine);

    setEncoderComputeUnits(EncoderComputeUnits::cpuAndNeuralEngine);
    setEncoderBackend(EncoderBackend::coreMLWithMel);
    setDecoderBackend(DecoderBackend::coreML);
    setDecoderComputeUnits(DecoderComputeUnits::cpuAndNeuralEngine);
}

bool Whisper::isOnNeuralEngineThroughout() const
{
    return chosenEncoderBackend == EncoderBackend::coreMLWithMel
           && chosenComputeUnits == EncoderComputeUnits::cpuAndNeuralEngine
           && chosenDecoderBackend == DecoderBackend::coreML
           && chosenDecoderUnits == DecoderComputeUnits::cpuAndNeuralEngine;
}

#if EACP_HAS_COREML
const eacp::ML::ComputePlan& Whisper::encoderComputePlan()
{
    if (!coreMLEncoder)
        throw std::logic_error {"the encoder's compute plan is Core ML's, and "
                                "this Whisper was not prepared with it"};

    return coreMLEncoder->computePlan();
}

eacp::ML::ComputePlan Whisper::melComputePlan() const
{
    if (!coreMLEncoder || !coreMLEncoder->includesMel())
        throw std::logic_error {"the mel's compute plan is Core ML's, and this "
                                "Whisper's mel is not on it"};

    return coreMLEncoder->melComputePlan();
}

const CoreMLDecoder& Whisper::requireCoreMLDecoder() const
{
    if (!coreMLDecoder)
        throw std::logic_error {"the decoder's compute plans are Core ML's, and "
                                "this Whisper was not prepared with it"};

    return *coreMLDecoder;
}

eacp::ML::ComputePlan Whisper::sequenceStartComputePlan() const
{
    return requireCoreMLDecoder().startComputePlan();
}

eacp::ML::ComputePlan Whisper::decoderStepComputePlan() const
{
    return requireCoreMLDecoder().stepComputePlan();
}
#endif

BufferRange Whisper::sequenceSlots(int first, int count) const
{
    constexpr auto slotBytes = (int) sizeof(std::uint32_t);
    return {&*sequenceTokens, first * slotBytes, count * slotBytes};
}

// Greedy sampling over the last row of the step's logits, which is the
// distribution over the token that follows everything decoded so far. The row
// is bound as a range rather than the whole buffer — the same ranged bind the
// KV cache needed — so a prompt step's earlier rows are neither scanned nor
// copied, and the answer lands in the sequence slot the next step embeds.
void Whisper::encodeSampling(ComputePass& pass,
                             int rowCount,
                             const Buffer& mask,
                             int slot)
{
    const auto rowLength = decoder->shape().logitElementCount();
    const auto rowBytes = floatBytes(rowLength);

    selection.encode(
        pass,
        BufferRange {&*logitBuffer, (rowCount - 1) * rowBytes, rowBytes},
        mask,
        sequenceSlots(slot, 1),
        1,
        rowLength);
}

void Whisper::encodeStep(ComputePass& pass, int step)
{
    const auto promptLength = promptTokens.size();

    if (step == 0)
    {
        decoder->beginSequence(
            pass, *encodedBuffer, *decoderWeights, audioContextPositions);
        pass.barrier();

        decoder->step(pass,
                      sequenceSlots(0, promptLength),
                      promptLength,
                      *decoderWeights,
                      *logitBuffer);
        pass.barrier();
        encodeSampling(pass, promptLength, *firstStepMaskBuffer, promptLength);
        return;
    }

    decoder->step(pass,
                  sequenceSlots(promptLength + step - 1, 1),
                  1,
                  *decoderWeights,
                  *logitBuffer);
    pass.barrier();
    encodeSampling(pass, 1, *laterStepMaskBuffer, promptLength + step);
}

TokenId Whisper::sampledToken(CommandBuffer& commands, int step) const
{
    auto id = std::uint32_t {};
    commands.read(*sequenceTokens,
                  &id,
                  (int) sizeof(id),
                  (int) sizeof(id) * (promptTokens.size() + step));

    return (TokenId) id;
}

TokenId Whisper::endOfTextToken() const
{
    return modelConfig.endOfSequenceToken != ModelConfig::noToken
               ? modelConfig.endOfSequenceToken
               : vocabulary->specials().endOfText;
}

Vector<TokenId> Whisper::transcribe(Span<const float> samples)
{
    beginRun(samples);
    encodeSeconds = encodeAudio();

    return decodeTranscript();
}

// The mel is committed and read into the prediction's input before the
// encoder's Async exists, so the samples, the mel and the sample buffer are
// free the moment this returns; only the rows and the decoder's state wait
// for the resolve, and runInFlight keeps a second run off them until then.
eacp::Threads::Async<Vector<TokenId>>
    Whisper::transcribeAsync(Span<const float> samples)
{
    const auto promise = eacp::Threads::AsyncPromise<Vector<TokenId>> {};

    if (!isOnCoreML(chosenEncoderBackend))
    {
        promise.resolve(transcribe(samples));
        return promise.get();
    }

#if EACP_HAS_COREML
    beginRun(samples);

    const auto start = Clock::now();
    auto encoded = startCoreMLEncode();
    runInFlight = true;

    const auto decode = [this, promise, start](const eacp::ML::Result& result)
    {
        runInFlight = false;
        encodeSeconds = secondsSince(start);
        predictSeconds = coreMLEncoder->lastPredictSeconds();

        if (coreMLEncoder->includesMel())
            melSeconds = coreMLEncoder->lastMelPredictSeconds();

        if (!result.ok)
        {
            promise.reject("Core ML refused the encoder's prediction: "
                           + result.error);
            return;
        }

        // Resolved outside the try, so that a caller's continuation that
        // throws is not taken for a failed decode and swallowed.
        auto tokens = Vector<TokenId> {};

        try
        {
            tokens = decodeTranscript();
        }
        catch (const std::exception& failure)
        {
            promise.reject(failure.what());
            return;
        }

        promise.resolve(tokens);
    };

    const auto fail = [this, promise](const std::string& error)
    {
        runInFlight = false;
        promise.reject(error);
    };

    encoded.then(decode, fail);

    return promise.get();
#else
    throw std::logic_error {"this build has no Core ML encoder to run"};
#endif
}

#if EACP_HAS_COREML
eacp::Threads::Async<eacp::ML::Result> Whisper::startCoreMLEncode()
{
    const auto positions = encodedPositions();

    if (coreMLEncoder->includesMel())
    {
        const auto samples = Span<const float> {paddedSamples.data(), windowSamples};

        return rowsStayInCoreML()
                   ? coreMLEncoder->encodeAsync(samples, positions)
                   : coreMLEncoder->encodeAsync(samples, *encodedBuffer, positions);
    }

    commitMel();

    return rowsStayInCoreML()
               ? coreMLEncoder->encodeAsync(*melBuffer, positions)
               : coreMLEncoder->encodeAsync(*melBuffer, *encodedBuffer, positions);
}
#endif

void Whisper::beginRun(Span<const float> samples)
{
    requirePrepared();
    requireIdle();

    if (samples.size() > windowSamples)
        throw ModelError {"this run holds " + std::to_string(samples.size())
                          + " samples and one window is "
                          + std::to_string(windowSamples)
                          + "; chunking a longer recording is a layer that does "
                            "not exist yet"};

    uploadSamples(samples);
    uploadPrompt();

    decodeSeconds = 0.0;
    predictSeconds = 0.0;
    melSeconds = 0.0;
    stepCount = 0;
}

// The search is HF's greedy generate, one command buffer to a step and
// stepsInFlight of them in the air: step k + 1 is recorded and submitted before
// the host asks the GPU for step k, so the two overlap instead of taking turns.
// Each step's token is read out of that step's own command buffer, which waits
// for it alone — Buffer::read waits for the newest submission, and would
// therefore wait for the step still running — and the run ends on
// `<|endoftext|>`, the token limit or the window's end, with only the steps
// already in the air computed past it.
Vector<TokenId> Whisper::decodeTranscript()
{
    sequenceStartSeconds = 0.0;
    decoderPredictSeconds = 0.0;

    if (chosenDecoderBackend == DecoderBackend::coreML)
        return decodeTranscriptOnCoreML();

    const auto endOfText = endOfTextToken();
    const auto promptLength = promptTokens.size();

    // How many steps there is room for: the transcript's own limit, and the
    // window's — step j samples into slot promptLength + j, and the sequence
    // buffer holds one slot per position and one more.
    const auto stepLimit = std::min(
        maximumTokenCount, decoder->shape().maxPositions - promptLength + 1);

    // A CommandBuffer is neither copyable nor movable, so the ring holds them
    // in place. Slot j % stepsInFlight belongs to step j, and is replaced only
    // once that step's token has been read.
    auto inFlight = std::array<std::optional<CommandBuffer>, stepsInFlight> {};

    const auto startStep = [&](int step)
    {
        auto& commands = inFlight[step % stepsInFlight].emplace(*gpu);

        // Concurrent for the encode pass's reason and with the same
        // arithmetic: a step is some sixty dispatches and all but a few of its
        // boundaries are barriers, and the few that are not are each layer's
        // three self-attention projections. Those are small — one token's row
        // against a 384-wide weight — which is why overlapping them is worth
        // what the barriers around them cost: 21.8 ms to 21.0 ms for the 25
        // steps of jfk.wav, and 0.87 ms a step to 0.84 ms.
        //
        // The eight cross-attention projections beginSequence opens with
        // overlap here too, and they are the largest independent set there is
        // — 1500 encoder rows each. Giving them a concurrent pass of their own
        // against a serial pass for the steps was measured and changed
        // nothing: at that size a single projection already fills the device,
        // so there is nothing for a second one to overlap with.
        {
            auto pass = commands.beginCompute({}, DispatchOrder::Concurrent);
            encodeStep(pass, step);
        }

        commands.submit();
    };

    const auto decodeStart = Clock::now();

    auto transcript = Vector<TokenId> {};
    auto nextStep = 0;

    while (nextStep < stepsInFlight && nextStep < stepLimit)
    {
        startStep(nextStep);
        ++nextStep;
    }

    for (auto step = 0; step < nextStep; ++step)
    {
        const auto sampled = sampledToken(*inFlight[step % stepsInFlight], step);
        ++stepCount;

        if (sampled == endOfText)
            break;

        transcript.add(sampled);

        // The command buffer just read is the ring slot the next step records
        // into, and exactly one step is started per step read, so the ring
        // refills without ever overwriting one that is still running.
        if (nextStep < stepLimit)
        {
            startStep(nextStep);
            ++nextStep;
        }
    }

    decodeSeconds = secondsSince(decodeStart);

    return transcript;
}

// The same search on the Core ML decoder, one blocking prediction a step. The
// prompt goes in with the sequence start, whose prediction is the first step
// and samples under the first step's mask, as the kernels' prompt step does;
// the limits are the kernels' too. The token a step returns is what the next
// step embeds, and the host sees each one, since it has to write the step's
// key and value rows into the caches anyway.
Vector<TokenId> Whisper::decodeTranscriptOnCoreML()
{
#if EACP_HAS_COREML
    const auto endOfText = endOfTextToken();
    const auto promptLength = promptTokens.size();
    const auto stepLimit = std::min(
        maximumTokenCount, decoder->shape().maxPositions - promptLength + 1);

    const auto decodeStart = Clock::now();

    const auto beginOver = [&](const auto& encoderRows)
    {
        return (TokenId) coreMLDecoder->beginSequence(
            encoderRows, encodedPositions(), promptTokens, firstStepSuppressionRow);
    };

    auto sampled = rowsStayInCoreML()
                       ? beginOver(coreMLEncoder->rowsAt(encodedPositions()))
                       : beginOver(*encodedBuffer);

    auto transcript = Vector<TokenId> {};

    for (auto step = 0; step < stepLimit; ++step)
    {
        if (step > 0)
            sampled =
                (TokenId) coreMLDecoder->step(sampled, laterStepSuppressionRow);

        ++stepCount;

        if (sampled == endOfText)
            break;

        transcript.add(sampled);
    }

    decodeSeconds = secondsSince(decodeStart);
    sequenceStartSeconds = coreMLDecoder->lastSequenceStartSeconds();
    decoderPredictSeconds = coreMLDecoder->sequencePredictSeconds();

    return transcript;
#else
    throw std::logic_error {"this build has no Core ML decoder to run"};
#endif
}

std::string Whisper::transcribeText(Span<const float> samples)
{
    const auto tokens = transcribe(samples);
    return textForTokens(tokens);
}

std::string Whisper::textForTokens(Span<const TokenId> tokens) const
{
    requireLoaded();
    return vocabulary->decode(tokens);
}
} // namespace WSP
