// Checks the kernel images that the KernelProgram library returns:
//   check <library> <reference directory> <expected setup entry, or "">
// Every image must contain its entry point and match the one compiled in a session. With
// prebuilt kernels (an expected setup entry), closures of the same type share one image.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef const char *(*image_fn)(const char **code, size_t *len);

static char *slurp(const char *dir, const char *name, const char *ext, size_t *len) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.%s", dir, name, ext);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *data = malloc(*len + 1);
    *len = fread(data, 1, *len, f);
    data[*len] = 0;
    fclose(f);
    return data;
}

static int contains(const char *code, size_t len, const char *s) {
    size_t n = strlen(s);
    for (size_t i = 0; i + n <= len; i++)
        if (!memcmp(code + i, s, n)) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 3; }
    // function, something its code must contain
    const char *checks[][2] = {
        {"saxpy_f32", ".target sm_70"}, {"saxpy_f64", ".target sm_70"},
        {"saxpy_sm80", ".target sm_80"}, {"parent_ptx", ".entry _Z12child_kernel"},
        {"fill_native", ".text"}, {"closure_ptx", ".entry"}, {"capture_ptx", ".entry"},
        {"capture3_ptx", ".entry"}, {"type_ptx", ".entry"}, {"values_ptx", ".entry"},
        {"ext_ptx", ".entry"}, {"precompiled_ptx", ".entry"},
    };
    const char *capture_code[2] = {NULL, NULL};
    int failures = 0;
    for (size_t i = 0; i < sizeof checks / sizeof checks[0]; i++) {
        const char *name = checks[i][0];
        image_fn fn = (image_fn)dlsym(lib, name);
        const char *code = NULL;
        size_t len = 0;
        const char *entry = fn ? fn(&code, &len) : NULL;
        size_t ref_len, ref_entry_len;
        char *ref = slurp(argv[2], name, "code", &ref_len);
        char *ref_entry = slurp(argv[2], name, "entry", &ref_entry_len);
        int ok = entry && *entry && code && contains(code, len, entry) &&
                 contains(code, len, checks[i][1]) && ref && ref_entry &&
                 ref_len == len && !memcmp(ref, code, len) && !strcmp(ref_entry, entry);
        printf("%s %s: %s, %zu bytes\n", ok ? "ok  " : "FAIL", name, entry ? entry : "-", len);
        failures += !ok;
        if (!strcmp(name, "capture_ptx")) capture_code[0] = code;
        if (!strcmp(name, "capture3_ptx")) capture_code[1] = code;
        if (!ok && code) {  // for comparing with the reference
            char path[4096];
            snprintf(path, sizeof path, "%s.code", name);
            FILE *f = fopen(path, "wb");
            if (f) { fwrite(code, 1, len, f); fclose(f); }
        }
    }
    const char *(*setup)(void) = (const char *(*)(void))dlsym(lib, "setup_entry");
    const char *entry = setup ? setup() : NULL;
    int ok = entry && (*argv[3] ? strstr(entry, argv[3]) != NULL : !*entry);
    printf("%s setup_entry: \"%s\"\n", ok ? "ok  " : "FAIL", entry ? entry : "-");
    failures += !ok;
    if (*argv[3]) {  // two launches of closures of the same type, with one image
        ok = capture_code[0] && capture_code[0] == capture_code[1];
        printf("%s capture_ptx and capture3_ptx share one image\n", ok ? "ok  " : "FAIL");
        failures += !ok;
    }
    return failures != 0;
}
