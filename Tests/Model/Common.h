#pragma once

#include <WhisperEACP/Model/Model.h>

#include <NanoTest/NanoTest.h>

#include <eacp/Core/Utils/Environment.h>
#include <eacp/Core/Utils/FilePath.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

// A safetensors file is small enough to write by hand, so the bulk of this
// suite needs no download at all: every header below is assembled here, byte
// for byte, and parsed straight back.
namespace WSP::Testing
{
inline Vector<std::uint8_t> assembleWithLength(std::uint64_t declaredLength,
                                               std::string_view header,
                                               const Vector<std::uint8_t>& blob)
{
    auto file = Vector<std::uint8_t> {};
    file.resize(8);
    std::memcpy(file.data(), &declaredLength, sizeof(declaredLength));

    for (auto character: header)
        file.add(static_cast<std::uint8_t>(character));

    for (auto byte: blob)
        file.add(byte);

    return file;
}

inline Vector<std::uint8_t> assemble(std::string_view header,
                                     const Vector<std::uint8_t>& blob = {})
{
    return assembleWithLength(header.size(), header, blob);
}

template <typename Element>
Vector<std::uint8_t> toBytes(std::initializer_list<Element> values)
{
    auto bytes = Vector<std::uint8_t> {};
    bytes.resize(static_cast<int>(values.size() * sizeof(Element)));

    auto* out = bytes.data();

    for (auto value: values)
    {
        std::memcpy(out, &value, sizeof(Element));
        out += sizeof(Element);
    }

    return bytes;
}

// The same assembled bytes, on disk, for the path that maps a file instead of
// taking a buffer. Removed when the test that made it ends, so nothing is left
// in the temporary directory whether the test passed or threw.
class ScratchFile
{
public:
    ScratchFile(std::string_view name, const Vector<std::uint8_t>& bytes)
        : filePath(std::filesystem::temp_directory_path() / name)
    {
        auto out = std::ofstream {filePath, std::ios::binary | std::ios::trunc};
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }

    ScratchFile(const ScratchFile&) = delete;
    ScratchFile& operator=(const ScratchFile&) = delete;

    ~ScratchFile()
    {
        auto error = std::error_code {};
        std::filesystem::remove(filePath, error);
    }

    const std::filesystem::path& path() const { return filePath; }

private:
    std::filesystem::path filePath;
};

template <typename Body>
bool throwsModelError(Body&& body)
{
    try
    {
        body();
    }
    catch (const ModelError&)
    {
        return true;
    }
    catch (...)
    {
        return false;
    }

    return false;
}

template <typename Body>
bool throwsLogicError(Body&& body)
{
    try
    {
        body();
    }
    catch (const std::logic_error&)
    {
        return true;
    }
    catch (...)
    {
        return false;
    }

    return false;
}

inline bool nearlyEqual(float actual, float expected, float tolerance = 1.0e-6f)
{
    const auto difference = actual - expected;
    return (difference < 0 ? -difference : difference) <= tolerance;
}

// ModelFetch::directory() is where the runtime fetch put the four files — the
// entry point in Tests/Support/ModelTestMain.cpp is what fetched them, before
// the suite opened — and WHISPER_MODEL_DIR in the environment points at a
// checkout somebody already has instead. Either may be empty of the file a test
// wants, which is what the skips below are for.
inline std::filesystem::path modelDirectory()
{
    if (const auto fromEnvironment = eacp::getEnv("WHISPER_MODEL_DIR"))
        return {*fromEnvironment};

    return ModelFetch::directory();
}

inline std::filesystem::path modelFile(std::string_view name)
{
    return modelDirectory() / name;
}

inline bool hasModelFile(std::string_view name)
{
    auto error = std::error_code {};
    return std::filesystem::is_regular_file(modelFile(name), error);
}

// One Core ML cache for every test binary, fixed so the engine compile of the
// eighteen-context encoder, about 13.5 s, is paid once, and apart from the
// company's folder the apps compile into (ML::defaultCacheDirectory()), so a
// test's programs never count against the apps' budget or evict theirs, and a
// temporary directory is all a clean-up has to remove.
inline eacp::FilePath sharedCoreMLCacheDirectory()
{
    return eacp::FilePath::tempDirectory() / "whisper-eacp-tests" / "CoreML";
}
} // namespace WSP::Testing
