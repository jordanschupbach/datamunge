// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
/// @file blend.hpp
/// @brief C++ adapters for Blender file import and conversion.
#ifndef DATAMUNGE_CAD_BLEND_HPP
#define DATAMUNGE_CAD_BLEND_HPP

#include <string>
#include <vector>

namespace datamunge::cad {

struct Scene;

// Case-insensitive check for the one extension this module handles --
// Blender's own project format (contrast model3d_doc.h's IsModel3DPath,
// the formats the glTF/OBJ/... loaders take).
/// @brief Tests for a final ".blend" extension, ignoring ASCII case.
/// @param path Filename or full path.
/// @return Whether the path has the Blender extension.
/// @par Example
/// @code
/// const bool blend = datamunge::cad::IsBlendPath("chair.BLEND");  // true
/// @endcode
bool IsBlendPath(const std::string &path);

// How .blend files are imported (mep.opt.blend_importer):
//   Builtin -- mep's own .blend reader (blend_scene.h), no external
//              program. The default.
//   Auto    -- the builtin reader, falling back to the Blender CLI when
//              it fails and `blender` is on PATH.
//   Blender -- always the Blender CLI (`blender --background` exporting a
//              .glb), e.g. when modifiers must be applied.
/// @brief Selects the built-in reader, fallback behavior, or the Blender CLI.
/// @see SetBlendImporter(), ParseBlendImporter()
enum class BlendImporter {
    Builtin, ///< Use the built-in reader.
    Auto,    ///< Try the built-in reader first, then the Blender CLI.
    Blender  ///< Use the Blender CLI.
};
/// @brief Updates the process-wide Blender importer mode atomically.
/// @param mode The importer preference. The initial mode is Builtin.
/// @par Example
/// @code
/// datamunge::cad::SetBlendImporter(datamunge::cad::BlendImporter::Auto);
/// @endcode
void SetBlendImporter(BlendImporter mode);
/// @brief Reads the current process-wide importer mode.
/// @return The atomically stored mode.
/// @see SetBlendImporter()
BlendImporter GetBlendImporter();
// "builtin" / "auto" / "blender" <-> enum; unknown names return false.
/// @brief Parses an importer preference.
/// @param name "builtin", "auto", "blender", or empty for Builtin.
/// @param out Receives the mode for a recognized name.
/// @return True when the name is recognized and the output was assigned.
/// @par Example
/// @code
/// datamunge::cad::BlendImporter mode;
/// datamunge::cad::ParseBlendImporter("auto", &mode);  // true
/// @endcode
bool ParseBlendImporter(const std::string &name, BlendImporter *out);
/// @brief Returns the lowercase name for an importer preference.
/// @param mode Importer mode.
/// @return A static name, defaulting to "builtin" if the mode is unknown.
/// @see ParseBlendImporter()
const char *BlendImporterName(BlendImporter mode);

// Imports `blend_path` with the in-house reader straight into `out`: one
// Object3D per (mesh object, material slot), world transforms baked into
// the vertices (Y-up, like the glTF path), base colour / roughness /
// metallic from each material, and its base-colour image when one is
// linked (from disk, or the packed copy inside the .blend). Synchronous
// and fast (no subprocess). `warnings` (optional) receives what the
// reader saw but could not convert -- modifiers that were not applied,
// bone parenting, linked libraries. Returns false and sets *error when
// the file cannot be read or holds no mesh geometry.
/// @brief Appends mesh objects and decoded textures from a Blender project.
/// @param blend_path Input filename.
/// @param out Scene that receives the meshes, textures, objects, and source path.
/// @param error Optional destination for a diagnostic on failure.
/// @param warnings Optional destination for import warnings, replacing its contents on success.
/// @return True on success, or false if the file cannot be read or has no mesh geometry.
/// @throws std::bad_alloc If allocation fails.
/// @throws std::length_error If a channel or scene index exceeds its supported size.
/// @par Example
/// @code
/// datamunge::cad::Scene scene;
/// std::string error;
/// const bool loaded = datamunge::cad::LoadBlendFile("chair.blend", &scene, &error);
/// @endcode
bool LoadBlendFile(const std::string &blend_path, Scene *out, std::string *error,
                   std::vector<std::string> *warnings = nullptr);

// ---- Blender CLI path (opt-in, see BlendImporter) ----------------------

// True if a `blender` executable is found on PATH.
/// @brief Checks whether an executable named blender is available on PATH.
/// @return True when found by the supported POSIX lookup.
/// @see PrepareBlendConversionJob()
bool BlenderAvailable();

// Converts `blend_path` to a temporary glTF binary (.glb) by shelling out to
// `blender --background --python <bundled export script>`. Blocks the
// calling thread until Blender exits (native-only; POSIX fork/exec, no
// shell involved so `blend_path` needs no escaping). On success,
// *out_glb_path names a fresh temp file the caller should remove after
// importing it via LoadModel3DFile. Returns false and sets *error (Blender
// missing, or its own stderr tail on a conversion failure) otherwise.
// Kept only for callers that genuinely want to block (currently none in
// the editor itself -- see PrepareBlendConversionJob below for the async
// path Editor::OpenModel3DInPlace uses when the CLI importer is selected).
/// @brief Runs Blender synchronously to convert a project to a temporary GLB.
/// @param blend_path Input filename.
/// @param out_glb_path Receives the filename on success. Remove the file after use.
/// @param error Optional destination for a diagnostic on failure.
/// @return True for a successful conversion with a nonempty output file.
/// @throws std::bad_alloc If allocation fails.
/// @par Example
/// @code
/// std::string glb, error;
/// if (datamunge::cad::ConvertBlendToGltf("chair.blend", &glb, &error)) {
///     std::remove(glb.c_str());
/// }
/// @endcode
bool ConvertBlendToGltf(const std::string &blend_path, std::string *out_glb_path, std::string *error);

// Async counterpart, split around a caller-owned process spawn (JobManager
// in Editor's case) instead of this module's own blocking fork+waitpid --
// so the UI thread never stalls for the several seconds a real Blender
// invocation takes.
//
// PrepareBlendConversionJob does everything before the process exists:
// checks BlenderAvailable(), writes the bundled export script to a temp
// file, and picks argv/an output path -- cheap, synchronous, safe to call
// from the UI thread. On success, *out_argv is ready to hand to a job
// runner (argv[0] == "blender"), *out_script_path/*out_glb_path name the
// temp files FinishBlendConversionJob below needs afterward. Returns false
// (Blender missing, or a temp-file failure) without starting anything.
/// @brief Prepares the arguments and files for caller-owned asynchronous conversion.
/// @param blend_path Input filename.
/// @param out_argv Receives the argument list, starting with blender.
/// @param out_script_path Receives the temporary script filename.
/// @param out_glb_path Receives the temporary GLB filename.
/// @param error Optional destination for a diagnostic on failure.
/// @return True when the job is ready to start.
/// @throws std::bad_alloc If allocation fails.
/// @see FinishBlendConversionJob()
bool PrepareBlendConversionJob(const std::string &blend_path, std::vector<std::string> *out_argv,
                                std::string *out_script_path, std::string *out_glb_path, std::string *error);

// Call once the process started from PrepareBlendConversionJob's argv has
// exited. Removes the temp script file unconditionally, then validates the
// exit code and that a non-empty .glb actually landed at `glb_path` --
// exactly ConvertBlendToGltf's own post-wait validation, factored out so
// both the sync and async paths share one implementation. `child_output` is
// the process's collected stdout+stderr (order/interleaving doesn't matter,
// only used for the failure tail). On failure, removes `glb_path` too (if
// anything partial got written) and sets *error the same way
// ConvertBlendToGltf does.
/// @brief Cleans up a prepared job and validates its GLB output.
/// @param script_path Prepared script filename, removed on completion.
/// @param glb_path Output filename, removed on failure.
/// @param exit_code Exit code reported by the job runner.
/// @param child_output Combined stdout and stderr. The final 2,000 bytes appear on failure.
/// @param error Optional destination for a diagnostic on failure.
/// @return True when Blender exited successfully and wrote a nonempty output.
/// @throws std::bad_alloc If allocation fails.
/// @see PrepareBlendConversionJob()
bool FinishBlendConversionJob(const std::string &script_path, const std::string &glb_path, int exit_code,
                               const std::string &child_output, std::string *error);

} // namespace datamunge::cad
#endif
