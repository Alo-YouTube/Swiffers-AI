#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>
#include <objbase.h>
#include <shellapi.h>

#include <string>
#include <vector>

#include "WebView2.h"

static const wchar_t* kAppVersion = L"0.4.0";
static const wchar_t* kWindowClass = L"SWIFFERSWindow";
#define IDI_APP_ICON 101

struct AppState {
    HWND hwnd = nullptr;
    int port = 8765;
    std::wstring root;
    std::wstring url;
    ICoreWebView2Controller* controller = nullptr;
    ICoreWebView2* webview = nullptr;
    HANDLE job = nullptr;
    HANDLE proc = nullptr;
    bool startedBackend = false;
};

static AppState g_app;

static bool FileExists(const std::wstring& path) {
    DWORD attrs = GetFileAttributesW(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

static std::wstring FullPath(const std::wstring& path) {
    wchar_t buffer[32768];
    DWORD length = GetFullPathNameW(path.c_str(), 32768, buffer, nullptr);
    if (length == 0 || length >= 32768) return path;
    return std::wstring(buffer, length);
}

static std::wstring ExeDir() {
    wchar_t buffer[32768];
    DWORD length = GetModuleFileNameW(nullptr, buffer, 32768);
    std::wstring path(buffer, length);
    size_t pos = path.find_last_of(L"\\/");
    return pos == std::wstring::npos ? L"." : path.substr(0, pos);
}

static std::wstring FindProjectRoot() {
    std::wstring dir = ExeDir();
    if (FileExists(dir + L"\\run_app.py")) return FullPath(dir);
    std::wstring parent = FullPath(dir + L"\\..");
    if (FileExists(parent + L"\\run_app.py")) return parent;
    return FullPath(dir);
}

static std::wstring HealthBody(int port) {
    std::wstring result;
    HINTERNET session = WinHttpOpen(L"SWIFFERS/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) return result;
    WinHttpSetTimeouts(session, 800, 800, 800, 800);
    HINTERNET connect = WinHttpConnect(session, L"127.0.0.1", (INTERNET_PORT)port, 0);
    if (connect) {
        HINTERNET request = WinHttpOpenRequest(connect, L"GET", L"/api/health", nullptr,
                                               WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
        if (request) {
            if (WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                   WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                WinHttpReceiveResponse(request, nullptr)) {
                DWORD status = 0;
                DWORD statusSize = sizeof(status);
                if (WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusSize,
                                        WINHTTP_NO_HEADER_INDEX) && status == 200) {
                    char buffer[2048];
                    DWORD read = 0;
                    while (WinHttpReadData(request, buffer, sizeof(buffer) - 1, &read) && read > 0) {
                        buffer[read] = '\0';
                        int needed = MultiByteToWideChar(CP_UTF8, 0, buffer, (int)read, nullptr, 0);
                        if (needed > 0) {
                            std::wstring chunk((size_t)needed, L'\0');
                            MultiByteToWideChar(CP_UTF8, 0, buffer, (int)read, &chunk[0], needed);
                            result += chunk;
                        }
                        if (result.size() > 8000) break;
                    }
                }
            }
            WinHttpCloseHandle(request);
        }
        WinHttpCloseHandle(connect);
    }
    WinHttpCloseHandle(session);
    return result;
}

static bool BackendReady(int port) {
    std::wstring body = HealthBody(port);
    return body.find(L"swiffers-local") != std::wstring::npos &&
           body.find(kAppVersion) != std::wstring::npos;
}

static bool PortFree(int port) {
    SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((u_short)port);
    bool ok = bind(sock, (sockaddr*)&addr, sizeof(addr)) == 0;
    closesocket(sock);
    return ok;
}

static int FindFreePort(int start, int attempts) {
    for (int port = start; port < start + attempts; ++port) {
        if (PortFree(port)) return port;
    }
    return 0;
}

static bool StartBackend(int port) {
    std::wstring python = g_app.root + L"\\.venv\\Scripts\\python.exe";
    if (!FileExists(python)) python = g_app.root + L"\\runtime\\python.exe";
    if (!FileExists(python)) {
        MessageBoxW(nullptr,
                    L"Python-Umgebung nicht gefunden:\n.venv\\Scripts\\python.exe oder runtime\\python.exe\n\nBitte den Installer ausfuehren oder die Installation laut docs\\INSTALLATION.md einrichten.",
                    L"SWIFFERS", MB_ICONERROR);
        return false;
    }
    std::wstring dataDir = g_app.root + L"\\data";
    std::wstring logsDir = dataDir + L"\\logs";
    CreateDirectoryW(dataDir.c_str(), nullptr);
    CreateDirectoryW(logsDir.c_str(), nullptr);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE logHandle = CreateFileW((logsDir + L"\\app.log").c_str(), FILE_APPEND_DATA,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE nulHandle = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = nulHandle;
    si.hStdOutput = logHandle != INVALID_HANDLE_VALUE ? logHandle : INVALID_HANDLE_VALUE;
    si.hStdError = logHandle != INVALID_HANDLE_VALUE ? logHandle : INVALID_HANDLE_VALUE;

    std::wstring command = L"\"" + python + L"\" \"" + g_app.root + L"\\run_app.py\" --port " +
                           std::to_wstring(port) + L" --no-browser";
    std::vector<wchar_t> cmdBuffer(command.begin(), command.end());
    cmdBuffer.push_back(L'\0');

    g_app.job = CreateJobObjectW(nullptr, nullptr);
    if (g_app.job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_app.job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }

    SetEnvironmentVariableW(L"PYTHONUNBUFFERED", L"1");
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");

    PROCESS_INFORMATION pi{};
    DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED;
    BOOL created = CreateProcessW(python.c_str(), cmdBuffer.data(), nullptr, nullptr, TRUE, flags,
                                  nullptr, g_app.root.c_str(), &si, &pi);
    if (logHandle != INVALID_HANDLE_VALUE) CloseHandle(logHandle);
    if (nulHandle != INVALID_HANDLE_VALUE) CloseHandle(nulHandle);
    if (!created) {
        DWORD err = GetLastError();
        if (g_app.job) {
            CloseHandle(g_app.job);
            g_app.job = nullptr;
        }
        wchar_t message[512];
        swprintf(message, 512, L"Backend konnte nicht gestartet werden (Fehler %lu).", (unsigned long)err);
        MessageBoxW(nullptr, message, L"SWIFFERS", MB_ICONERROR);
        return false;
    }
    if (g_app.job) AssignProcessToJobObject(g_app.job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    g_app.proc = pi.hProcess;
    g_app.startedBackend = true;
    return true;
}

static bool WaitForBackend(int port, int seconds) {
    ULONGLONG deadline = GetTickCount64() + (ULONGLONG)seconds * 1000;
    while (GetTickCount64() < deadline) {
        if (BackendReady(port)) return true;
        if (g_app.proc && WaitForSingleObject(g_app.proc, 0) == WAIT_OBJECT_0) return false;
        Sleep(250);
    }
    return BackendReady(port);
}

static void StopOwnBackend() {
    if (!g_app.startedBackend) return;
    if (g_app.job) {
        CloseHandle(g_app.job);
        g_app.job = nullptr;
    }
    if (g_app.proc) {
        WaitForSingleObject(g_app.proc, 2500);
        TerminateProcess(g_app.proc, 0);
        CloseHandle(g_app.proc);
        g_app.proc = nullptr;
    }
    g_app.startedBackend = false;
}

static void ShowWebViewError(const wchar_t* message, HRESULT hr) {
    wchar_t buffer[1024];
    swprintf(buffer, 1024, L"%s\n\nFehlercode: 0x%08lX", message, (unsigned long)hr);
    MessageBoxW(g_app.hwnd, buffer, L"SWIFFERS", MB_ICONERROR);
}

class ControllerHandler : public ICoreWebView2CreateCoreWebView2ControllerCompletedHandler {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) ||
            IsEqualIID(riid, IID_ICoreWebView2CreateCoreWebView2ControllerCompletedHandler)) {
            *ppv = this;
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&ref_); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG value = (ULONG)InterlockedDecrement(&ref_);
        if (value == 0) delete this;
        return value;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT errorCode, ICoreWebView2Controller* result) override {
        if (FAILED(errorCode) || !result) {
            ShowWebViewError(L"WebView2-Controller konnte nicht erstellt werden.", errorCode);
            PostMessageW(g_app.hwnd, WM_CLOSE, 0, 0);
            return S_OK;
        }
        g_app.controller = result;
        result->AddRef();
        result->put_IsVisible(TRUE);
        RECT rc{};
        GetClientRect(g_app.hwnd, &rc);
        result->put_Bounds(rc);
        ICoreWebView2* web = nullptr;
        if (SUCCEEDED(result->get_CoreWebView2(&web)) && web) {
            g_app.webview = web;
            ICoreWebView2Settings* settings = nullptr;
            if (SUCCEEDED(web->get_Settings(&settings)) && settings) {
                settings->put_IsStatusBarEnabled(FALSE);
                settings->put_AreDefaultContextMenusEnabled(TRUE);
                settings->put_IsZoomControlEnabled(TRUE);
                settings->Release();
            }
            web->Navigate(g_app.url.c_str());
        }
        result->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        return S_OK;
    }

private:
    LONG ref_ = 1;
};

class EnvironmentHandler : public ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) ||
            IsEqualIID(riid, IID_ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler)) {
            *ppv = this;
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&ref_); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG value = (ULONG)InterlockedDecrement(&ref_);
        if (value == 0) delete this;
        return value;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT errorCode, ICoreWebView2Environment* result) override {
        if (FAILED(errorCode) || !result) {
            ShowWebViewError(L"WebView2 konnte nicht initialisiert werden.\nIst die WebView2 Runtime installiert?", errorCode);
            PostMessageW(g_app.hwnd, WM_CLOSE, 0, 0);
            return S_OK;
        }
        ControllerHandler* handler = new ControllerHandler();
        result->CreateCoreWebView2Controller(g_app.hwnd, handler);
        handler->Release();
        return S_OK;
    }

private:
    LONG ref_ = 1;
};

typedef HRESULT(STDAPICALLTYPE* CreateEnvironmentWithOptionsFn)(
    PCWSTR, PCWSTR, ICoreWebView2EnvironmentOptions*,
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler*);

static void InitWebView2() {
    std::wstring loader = g_app.root + L"\\WebView2Loader.dll";
    if (!FileExists(loader)) loader = ExeDir() + L"\\WebView2Loader.dll";
    HMODULE module = LoadLibraryW(loader.c_str());
    if (!module) {
        MessageBoxW(g_app.hwnd, L"WebView2Loader.dll wurde nicht gefunden.", L"SWIFFERS", MB_ICONERROR);
        PostMessageW(g_app.hwnd, WM_CLOSE, 0, 0);
        return;
    }
    CreateEnvironmentWithOptionsFn createEnv =
        (CreateEnvironmentWithOptionsFn)GetProcAddress(module, "CreateCoreWebView2EnvironmentWithOptions");
    if (!createEnv) {
        MessageBoxW(g_app.hwnd, L"WebView2Loader.dll ist unvollstaendig.", L"SWIFFERS", MB_ICONERROR);
        PostMessageW(g_app.hwnd, WM_CLOSE, 0, 0);
        return;
    }
    std::wstring dataDir = g_app.root + L"\\data\\webview2";
    CreateDirectoryW((g_app.root + L"\\data").c_str(), nullptr);
    EnvironmentHandler* handler = new EnvironmentHandler();
    HRESULT hr = createEnv(nullptr, dataDir.c_str(), nullptr, handler);
    handler->Release();
    if (FAILED(hr)) {
        ShowWebViewError(L"WebView2-Environment konnte nicht erstellt werden.", hr);
        PostMessageW(g_app.hwnd, WM_CLOSE, 0, 0);
    }
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
        case WM_SIZE:
            if (g_app.controller) {
                RECT rc{0, 0, LOWORD(lParam), HIWORD(lParam)};
                g_app.controller->put_Bounds(rc);
            }
            return 0;
        case WM_ERASEBKGND: {
            HDC dc = (HDC)wParam;
            RECT rc{};
            GetClientRect(hwnd, &rc);
            HBRUSH brush = CreateSolidBrush(RGB(12, 12, 11));
            FillRect(dc, &rc, brush);
            DeleteObject(brush);
            return 1;
        }
        case WM_DESTROY:
            if (g_app.webview) {
                g_app.webview->Release();
                g_app.webview = nullptr;
            }
            if (g_app.controller) {
                g_app.controller->Close();
                g_app.controller->Release();
                g_app.controller = nullptr;
            }
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int showCommand) {
    SetProcessDPIAware();
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    WSADATA wsa{};
    bool wsaStarted = WSAStartup(MAKEWORD(2, 2), &wsa) == 0;

    g_app.root = FindProjectRoot();
    if (!FileExists(g_app.root + L"\\run_app.py")) {
        MessageBoxW(nullptr,
                    L"Projektdateien nicht gefunden. SWIFFERS.exe muss im SWIFFERS-Projektordner liegen.",
                    L"SWIFFERS", MB_ICONERROR);
        if (wsaStarted) WSACleanup();
        CoUninitialize();
        return 1;
    }

    int requestedPort = 8765;
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv) {
        for (int i = 1; i + 1 < argc; ++i) {
            if (wcscmp(argv[i], L"--port") == 0) {
                int parsed = _wtoi(argv[i + 1]);
                if (parsed > 0 && parsed < 65536) requestedPort = parsed;
            }
        }
        LocalFree(argv);
    }

    int port = requestedPort;
    if (!BackendReady(port)) {
        if (!PortFree(port)) {
            int freePort = FindFreePort(port + 1, 20);
            if (freePort == 0) {
                MessageBoxW(nullptr, L"Kein freier Port fuer das Backend gefunden.", L"SWIFFERS", MB_ICONERROR);
                if (wsaStarted) WSACleanup();
                CoUninitialize();
                return 1;
            }
            port = freePort;
        }
        if (!StartBackend(port) || !WaitForBackend(port, 45)) {
            MessageBoxW(nullptr,
                        L"Das lokale Backend konnte nicht gestartet werden.\nDetails: data\\logs\\app.log",
                        L"SWIFFERS", MB_ICONERROR);
            StopOwnBackend();
            if (wsaStarted) WSACleanup();
            CoUninitialize();
            return 1;
        }
    }
    g_app.port = port;
    g_app.url = L"http://127.0.0.1:" + std::to_wstring(port) + L"/";

    HICON appIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP_ICON));
    if (!appIcon) appIcon = LoadIconW(nullptr, IDI_APPLICATION);
    HICON appIconSmall = (HICON)LoadImageW(
        instance, MAKEINTRESOURCEW(IDI_APP_ICON), IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0);
    if (!appIconSmall) appIconSmall = appIcon;

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = appIcon;
    wc.hIconSm = appIconSmall;
    wc.hbrBackground = CreateSolidBrush(RGB(12, 12, 11));
    wc.lpszClassName = kWindowClass;
    RegisterClassExW(&wc);

    int width = 1320;
    int height = 880;
    int screenW = GetSystemMetrics(SM_CXSCREEN);
    int screenH = GetSystemMetrics(SM_CYSCREEN);
    g_app.hwnd = CreateWindowExW(0, kWindowClass, L"SWIFFERS", WS_OVERLAPPEDWINDOW,
                                 (screenW - width) / 2, (screenH - height) / 2, width, height,
                                 nullptr, nullptr, instance, nullptr);
    if (!g_app.hwnd) {
        StopOwnBackend();
        if (wsaStarted) WSACleanup();
        CoUninitialize();
        return 1;
    }
    SendMessageW(g_app.hwnd, WM_SETICON, ICON_BIG, (LPARAM)appIcon);
    SendMessageW(g_app.hwnd, WM_SETICON, ICON_SMALL, (LPARAM)appIconSmall);
    ShowWindow(g_app.hwnd, showCommand);
    UpdateWindow(g_app.hwnd);
    InitWebView2();

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    StopOwnBackend();
    if (wsaStarted) WSACleanup();
    CoUninitialize();
    return 0;
}
