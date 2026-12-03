// Builds the code asset package:datamunge/datamunge_dart (the library lib/src/rosetta.dart loads) from
// the Rosetta-generated C++ parts in native/, linking the datamunge C++ library: the installed one,
// found through pkg-config, or a static one built from a datamunge checkout by
// cmake/BuildBundledCore.cmake. Hooks see a filtered environment, so the application configures this
// in its pubspec.yaml (environment variables of the same meaning are honoured when they get through):
//
//   hooks:
//     user_defines:
//       datamunge:
//         pkg_config_path: /opt/datamunge/lib/pkgconfig   # PKG_CONFIG_PATH
//         use_system_lib: false                           # DATAMUNGE_USE_SYSTEM_LIB=0
//         source_dir: ../datamunge                        # DATAMUNGE_SOURCE_DIR
import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

Future<List<String>> _pkgConfig(List<String> args, Map<String, String> environment) async {
  final result = await Process.run('pkg-config', [...args, 'datamunge'], environment: environment);
  if (result.exitCode != 0) {
    throw StateError('datamunge: pkg-config cannot find datamunge (datamunge.pc on PKG_CONFIG_PATH): ${result.stderr}');
  }
  return (result.stdout as String).trim().split(RegExp(r'\s+')).where((word) => word.isNotEmpty).toList();
}

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) return;
    final environment = Map<String, String>.of(Platform.environment);
    final defines = input.userDefines;
    final pkgConfigPath = defines['pkg_config_path'];
    if (pkgConfigPath is String && pkgConfigPath.isNotEmpty) environment['PKG_CONFIG_PATH'] = pkgConfigPath;
    final useSystemLib = defines['use_system_lib'];
    final bundled = useSystemLib == false || (useSystemLib == null && environment['DATAMUNGE_USE_SYSTEM_LIB'] == '0');
    if (bundled) {
      final source = defines.path('source_dir')?.toFilePath() ??
          environment['DATAMUNGE_SOURCE_DIR'] ??
          (throw StateError('datamunge: use_system_lib: false needs source_dir (a datamunge checkout)'));
      final prefix = input.outputDirectoryShared.resolve('datamunge-core').toFilePath();
      final result = await Process.run('cmake', [
        '-DDATAMUNGE_SOURCE_DIR=$source',
        '-DDATAMUNGE_CORE_PREFIX=$prefix',
        '-P',
        '$source/cmake/BuildBundledCore.cmake',
      ]);
      if (result.exitCode != 0) throw StateError('datamunge: building the bundled core failed\n${result.stderr}');
      environment['PKG_CONFIG_PATH'] = '$prefix/lib/pkgconfig';
    }
    final cflags = await _pkgConfig(['--cflags'], environment);
    final libs = await _pkgConfig([if (bundled) '--static', '--libs'], environment);
    final libdir = (await _pkgConfig(['--variable=libdir'], environment)).join(' ');
    final targetOS = input.config.code.targetOS;
    final sources = Directory.fromUri(input.packageRoot.resolve('native/'))
        .listSync()
        .whereType<File>()
        .map((file) => 'native/${file.uri.pathSegments.last}')
        .where((name) => name.endsWith('.cpp'))
        .toList()
      ..sort();
    // -L/-l go after the sources (a static core must follow the objects that use it).
    await CBuilder.library(
      name: 'datamunge_dart',
      assetName: 'datamunge_dart',
      sources: sources,
      includes: ['native'],
      language: Language.cpp,
      std: 'c++23',
      libraryDirectories: [for (final word in libs) if (word.startsWith('-L')) word.substring(2)],
      libraries: [for (final word in libs) if (word.startsWith('-l')) word.substring(2)],
      flags: [
        ...cflags,
        for (final word in libs) if (!word.startsWith('-L') && !word.startsWith('-l')) word,
        // The installed core is a shared library, usually outside the loader's default path.
        if (!bundled && targetOS != OS.windows) '-Wl,-rpath,$libdir',
      ],
      optimizationLevel: OptimizationLevel.o1,
    ).run(input: input, output: output);
  });
}
