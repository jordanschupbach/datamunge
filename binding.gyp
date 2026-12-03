# The Node-API addon. Static: setup.js computes the machine-specific values at configure time
# (system core through pkg-config with DATAMUNGE_USE_SYSTEM_LIB=1, else the bundled core sources).
{
  'targets': [
    {
      # The C core (static_library, or 'none' when linking the system library).
      'target_name': 'datamunge_c',
      'type': '<!(node setup.js c_target_type)',
      'sources': [ '<!@(node setup.js c_sources)' ],
      'include_dirs': [ 'include' ],
      'defines': [ 'DATAMUNGE_C_BUILDING=1' ],
      'cflags': [ '<!@(node setup.js cflags)' ],
      'cflags_c': [ '-std=c17' ],
      # Linked into the shared addon.
      'conditions': [ [ 'OS!="win"', { 'cflags': [ '-fPIC' ] } ] ],
      'xcode_settings': { 'GCC_C_LANGUAGE_STANDARD': 'c17', 'MACOSX_DEPLOYMENT_TARGET': '10.15' },
      'msvs_settings': {
        'VCCLCompilerTool': { 'AdditionalOptions': [ '/std:c17', '/experimental:c11atomics' ] },
      },
    },
    {
      'target_name': 'datamungejs',
      'dependencies': [ 'datamunge_c' ],
      'sources': [ '<!@(node setup.js sources)' ],
      'include_dirs': [ '<!@(node setup.js include_dirs)' ],
      'libraries': [ '<!@(node setup.js libraries)' ],
      'library_dirs': [ '<!@(node setup.js library_dirs)' ],
      'ldflags': [ '<!@(node setup.js ldflags)' ],
      'cflags': [ '<!@(node setup.js cflags)' ],
      'cflags_cc': [ '-std=c++23', '<!@(node setup.js cflags)' ],
      'cflags!': [ '-fno-exceptions', '-fno-rtti' ],
      'cflags_cc!': [ '-fno-exceptions', '-fno-rtti', '-std=gnu++17', '-std=gnu++20' ],
      'xcode_settings': {
        'GCC_ENABLE_CPP_EXCEPTIONS': 'YES',
        'GCC_ENABLE_CPP_RTTI': 'YES',
        'CLANG_CXX_LIBRARY': 'libc++',
        'CLANG_CXX_LANGUAGE_STANDARD': 'c++23',
        # std::filesystem needs macOS 10.15+.
        'MACOSX_DEPLOYMENT_TARGET': '10.15',
        'OTHER_LDFLAGS': [ '<!@(node setup.js ldflags)' ],
      },
      'msvs_settings': {
        'VCCLCompilerTool': { 'ExceptionHandling': 1, 'AdditionalOptions': [ '/std:c++latest' ] },
      },
    },
  ],
}
