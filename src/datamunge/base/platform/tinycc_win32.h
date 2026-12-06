/** @file tinycc_win32.h
 *  @brief Private SDK declarations missing from TinyCC's bundled Windows headers.
 *
 *  Included after windows.h. These APIs are available on supported Windows 10/11
 *  hosts; the project toolchain supplies import definitions from the host DLLs.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_TINYCC_WIN32_H
#define DATAMUNGE_BASE_PLATFORM_TINYCC_WIN32_H
/** @brief Pointer-sized opaque Windows slim reader/writer lock storage. */
typedef struct { void* opaque; } SRWLOCK;
/** @brief Pointer-sized opaque Windows condition-variable storage. */
typedef struct { void* opaque; } CONDITION_VARIABLE;
WINBASEAPI void WINAPI InitializeSRWLock(SRWLOCK* lock);
WINBASEAPI void WINAPI AcquireSRWLockExclusive(SRWLOCK* lock);
WINBASEAPI void WINAPI ReleaseSRWLockExclusive(SRWLOCK* lock);
WINBASEAPI BOOLEAN WINAPI TryAcquireSRWLockExclusive(SRWLOCK* lock);
WINBASEAPI void WINAPI AcquireSRWLockShared(SRWLOCK* lock);
WINBASEAPI void WINAPI ReleaseSRWLockShared(SRWLOCK* lock);
WINBASEAPI void WINAPI InitializeConditionVariable(CONDITION_VARIABLE* condition);
WINBASEAPI BOOL WINAPI SleepConditionVariableSRW(CONDITION_VARIABLE* condition, SRWLOCK* lock,
                                               DWORD milliseconds, ULONG flags);
WINBASEAPI void WINAPI WakeConditionVariable(CONDITION_VARIABLE* condition);
WINBASEAPI void WINAPI WakeAllConditionVariable(CONDITION_VARIABLE* condition);
WINBASEAPI void WINAPI GetSystemTimePreciseAsFileTime(LPFILETIME time);
/** @brief OS entropy service, normally declared by ntsecapi.h under the RtlGenRandom alias. */
DECLSPEC_IMPORT BOOLEAN WINAPI SystemFunction036(void* buffer, ULONG bytes);
#define RtlGenRandom SystemFunction036
#endif
