/* Profiles: .cube LUTs, RGB gamma detection, the 'meta' dictionary and multi-language text
 * (registered in profile.c). */
#include "profile.h"

#include <lcms2_plugin.h>
#include <string.h>

/* .cube 3D LUTs ---------------------------------------------------------------------------------- */

/* Two problems with the device link cmsCreateDeviceLinkFromCubeFile builds (LittleCMS 2.20):
 *  - the grid is stored with the first CLUT input on the file's blue axis and the outputs in BGR
 *    order, so the link computes rev(f(rev(rgb))) instead of f(rgb);
 *  - the pipeline is [shaper] + float CLUT, which cannot be saved (an mAB tag needs curves, a
 *    16-bit CLUT and curves).
 * Rebuild AToB0 as shaper (or identity) curves, a 16-bit CLUT in RGB order and identity curves.
 * Returns 0, or -1 with an exception set. */
static cmsUInt16Number
to_word(float v)
{
    double d = (double)v * 65535.0 + 0.5;
    return d <= 0.0 ? 0 : d >= 65535.0 ? 65535 : (cmsUInt16Number)d;
}

/* A 1D-only .cube keeps its single curve set (an mAB with B curves alone). */
static int
rebuild_cube_pipeline(cmsHPROFILE h)
{
    cmsPipeline *lut = cmsReadTag(h, cmsSigAToB0Tag);
    if (lut == NULL)
        return 0;
    cmsStage *shaper = NULL, *clut = NULL;
    for (cmsStage *st = cmsPipelineGetPtrToFirstStage(lut); st != NULL; st = cmsStageNext(st)) {
        if (cmsStageType(st) == cmsSigCurveSetElemType && shaper == NULL)
            shaper = st;
        else if (cmsStageType(st) == cmsSigCLutElemType)
            clut = st;
    }
    cmsUInt16Number *tab16 = NULL;
    cmsUInt32Number n = 2;
    if (clut != NULL) {
        _cmsStageCLutData *d = cmsStageData(clut);
        if (!d->HasFloatValues || d->Params->nInputs != 3 || d->Params->nOutputs != 3) {
            PyErr_SetString(lcms2_Error, "unexpected .cube pipeline layout");
            return -1;
        }
        n = d->Params->nSamples[0];
        size_t nn = n;
        tab16 = PyMem_Malloc(nn * nn * nn * 3 * sizeof(cmsUInt16Number));
        if (tab16 == NULL) {
            PyErr_NoMemory();
            return -1;
        }
        const float *tab = d->Tab.TFloat;
        for (size_t r = 0; r < nn; r++)
            for (size_t g = 0; g < nn; g++)
                for (size_t b = 0; b < nn; b++) {
                    const float *src = tab + ((b * nn + g) * nn + r) * 3;
                    cmsUInt16Number *dst = tab16 + ((r * nn + g) * nn + b) * 3;
                    for (int c = 0; c < 3; c++)
                        dst[c] = to_word(src[2 - c]);
                }
    }
    cmsPipeline *out = cmsPipelineAlloc(NULL, 3, 3);
    int ok = out != NULL;
    ok = ok && cmsPipelineInsertStage(out, cmsAT_END,
                                      shaper ? cmsStageDup(shaper) : cmsStageAllocToneCurves(NULL, 3, NULL));
    if (tab16 != NULL) {
        ok = ok && cmsPipelineInsertStage(out, cmsAT_END, cmsStageAllocCLut16bit(NULL, n, 3, 3, tab16));
        ok = ok && cmsPipelineInsertStage(out, cmsAT_END, cmsStageAllocToneCurves(NULL, 3, NULL));
    }
    PyMem_Free(tab16);
    ok = ok && cmsWriteTag(h, cmsSigAToB0Tag, out);
    if (out != NULL)
        cmsPipelineFree(out);
    if (!ok) {
        lcms2_raise("cannot convert the .cube LUT to an ICC device link");
        return -1;
    }
    return 0;
}

PyObject *
lcms2_profile_from_cube(PyObject *self, PyObject *arg)
{
    (void)self;
    PyObject *path = NULL;
    if (!PyUnicode_FSConverter(arg, &path))
        return NULL;
    const char *cpath = PyBytes_AS_STRING(path);
    cmsHPROFILE h;
    lcms2_clear_error();
    Py_BEGIN_ALLOW_THREADS
    h = cmsCreateDeviceLinkFromCubeFileTHR(NULL, cpath);
    Py_END_ALLOW_THREADS
    Py_DECREF(path);
    if (h == NULL)
        return lcms2_raise("not a valid .cube file");
    if (rebuild_cube_pipeline(h) < 0) {
        cmsCloseProfile(h);
        return NULL;
    }
    return lcms2_wrap_profile(h);
}

/* Gamma detection ------------------------------------------------------------------------------------ */

PyObject *
lcms2_profile_detect_gamma(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *p;
    double precision;
    if (!PyArg_ParseTuple(args, "Od:profile_detect_gamma", &p, &precision))
        return NULL;
    cmsHPROFILE h = lcms2_get_profile(p);
    if (h == NULL)
        return NULL;
    double g;
    lcms2_clear_error();
    Py_BEGIN_ALLOW_THREADS
    g = cmsDetectRGBProfileGamma(h, precision);
    Py_END_ALLOW_THREADS
    if (g < 0)
        return lcms2_raise("cannot estimate the gamma of this profile");
    return PyFloat_FromDouble(g);
}

/* Wide strings ---------------------------------------------------------------------------------------- */

static PyObject *
wide_str(const wchar_t *s)
{
    if (s == NULL)
        return PyUnicode_FromString("");
    return PyUnicode_FromWideChar(s, (Py_ssize_t)wcslen(s));
}

/* Text of one translation of `mlu` (new reference). */
static PyObject *
mlu_text(const cmsMLU *mlu, const char lang[3], const char country[3])
{
    cmsUInt32Number n = cmsMLUgetWide(mlu, lang, country, NULL, 0);
    if (n < sizeof(wchar_t) * 2)
        return PyUnicode_FromString("");
    wchar_t *buf = PyMem_Malloc(n);
    if (buf == NULL)
        return PyErr_NoMemory();
    n = cmsMLUgetWide(mlu, lang, country, buf, n);
    Py_ssize_t len = 0, max = (Py_ssize_t)(n / sizeof(wchar_t));
    while (len < max && buf[len] != 0)
        len++;
    PyObject *out = PyUnicode_FromWideChar(buf, len);
    PyMem_Free(buf);
    return out;
}

/* The 'meta' dictionary --------------------------------------------------------------------------- */

PyObject *
lcms2_profile_read_dict(PyObject *self, PyObject *arg)
{
    (void)self;
    cmsHPROFILE h = lcms2_get_profile(arg);
    if (h == NULL)
        return NULL;
    PyObject *out = PyList_New(0);
    if (out == NULL)
        return NULL;
    lcms2_clear_error();
    cmsHANDLE dict = cmsIsTag(h, cmsSigMetaTag) ? cmsReadTag(h, cmsSigMetaTag) : NULL;
    if (dict == NULL)
        return out;
    for (const cmsDICTentry *e = cmsDictGetEntryList(dict); e != NULL; e = cmsDictNextEntry(e)) {
        PyObject *item = Py_BuildValue("(NN)", wide_str(e->Name), wide_str(e->Value));
        if (item == NULL || PyList_Append(out, item) < 0) {
            Py_XDECREF(item);
            Py_DECREF(out);
            return NULL;
        }
        Py_DECREF(item);
    }
    return out;
}

PyObject *
lcms2_profile_write_dict(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *p, *items;
    if (!PyArg_ParseTuple(args, "OO:profile_write_dict", &p, &items))
        return NULL;
    cmsHPROFILE h = lcms2_get_profile(p);
    if (h == NULL)
        return NULL;
    PyObject *seq = PySequence_Fast(items, "metadata items must be a sequence of (name, value) pairs");
    if (seq == NULL)
        return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    lcms2_clear_error();
    if (n == 0) {
        Py_DECREF(seq);
        if (cmsIsTag(h, cmsSigMetaTag) && !cmsWriteTag(h, cmsSigMetaTag, NULL))
            return lcms2_raise("cannot remove the metadata tag");
        Py_RETURN_NONE;
    }
    cmsHANDLE dict = cmsDictAlloc(NULL);
    if (dict == NULL) {
        Py_DECREF(seq);
        return lcms2_raise("cannot allocate the metadata dictionary");
    }
    /* cmsDictAddEntry prepends; add in reverse so a saved and reopened profile lists the entries
     * in the given order (the Python layer always reopens after writing). */
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        PyObject *name, *value;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, i), "UU;metadata items are (str, str) pairs", &name,
                              &value))
            goto fail;
        wchar_t *wn = PyUnicode_AsWideCharString(name, NULL);
        if (wn == NULL)
            goto fail;
        wchar_t *wv = PyUnicode_AsWideCharString(value, NULL);
        if (wv == NULL) {
            PyMem_Free(wn);
            goto fail;
        }
        int ok = cmsDictAddEntry(dict, wn, wv, NULL, NULL);
        PyMem_Free(wn);
        PyMem_Free(wv);
        if (!ok) {
            lcms2_raise("cannot add a metadata entry");
            goto fail;
        }
    }
    Py_DECREF(seq);
    int ok = cmsWriteTag(h, cmsSigMetaTag, dict);
    cmsDictFree(dict);
    if (!ok)
        return lcms2_raise("cannot write the metadata tag");
    Py_RETURN_NONE;

fail:
    Py_DECREF(seq);
    cmsDictFree(dict);
    return NULL;
}

/* Multi-language text ------------------------------------------------------------------------------ */

static int
locale_code(PyObject *obj, char out[3], const char *what)
{
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(obj, &n);
    if (s == NULL)
        return -1;
    if (n != 0 && n != 2) {
        PyErr_Format(PyExc_ValueError, "%s must be a 2-letter code (or empty), got %R", what, obj);
        return -1;
    }
    out[0] = n ? s[0] : 0;
    out[1] = n ? s[1] : 0;
    out[2] = 0;
    return 0;
}

static PyObject *
code_str(const char c[3])
{
    Py_ssize_t n = c[0] == 0 ? 0 : (c[1] == 0 ? 1 : 2);
    return PyUnicode_DecodeLatin1(c, n, NULL);
}

PyObject *
lcms2_profile_get_translations(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *p, *s;
    if (!PyArg_ParseTuple(args, "OO:profile_get_translations", &p, &s))
        return NULL;
    cmsHPROFILE h = lcms2_get_profile(p);
    cmsUInt32Number sig;
    if (h == NULL || lcms2_parse_signature(s, &sig, "tag signature") < 0)
        return NULL;
    PyObject *out = PyList_New(0);
    if (out == NULL)
        return NULL;
    lcms2_clear_error();
    const cmsMLU *mlu = cmsIsTag(h, (cmsTagSignature)sig) ? cmsReadTag(h, (cmsTagSignature)sig) : NULL;
    if (mlu == NULL)
        return out;
    cmsUInt32Number count = cmsMLUtranslationsCount(mlu);
    for (cmsUInt32Number i = 0; i < count; i++) {
        char lang[3] = {0}, country[3] = {0};
        if (!cmsMLUtranslationsCodes(mlu, i, lang, country))
            continue;
        PyObject *item = Py_BuildValue("(NNN)", code_str(lang), code_str(country), mlu_text(mlu, lang, country));
        if (item == NULL || PyList_Append(out, item) < 0) {
            Py_XDECREF(item);
            Py_DECREF(out);
            return NULL;
        }
        Py_DECREF(item);
    }
    return out;
}

PyObject *
lcms2_profile_set_translations(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *p, *s, *items;
    if (!PyArg_ParseTuple(args, "OOO:profile_set_translations", &p, &s, &items))
        return NULL;
    cmsHPROFILE h = lcms2_get_profile(p);
    cmsUInt32Number sig;
    if (h == NULL || lcms2_parse_signature(s, &sig, "tag signature") < 0)
        return NULL;
    PyObject *seq = PySequence_Fast(items, "translations must be a sequence of (language, country, text)");
    if (seq == NULL)
        return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n == 0) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "at least one translation is needed");
        return NULL;
    }
    lcms2_clear_error();
    cmsMLU *mlu = cmsMLUalloc(NULL, (cmsUInt32Number)n);
    if (mlu == NULL) {
        Py_DECREF(seq);
        return lcms2_raise("cannot allocate text");
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *lo, *co, *text;
        char l[3], c[3];
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, i), "UUU;translations are (language, country, text)",
                              &lo, &co, &text) ||
            locale_code(lo, l, "language") < 0 || locale_code(co, c, "country") < 0)
            goto fail;
        wchar_t *w = PyUnicode_AsWideCharString(text, NULL);
        if (w == NULL)
            goto fail;
        int ok = cmsMLUsetWide(mlu, l, c, w);
        PyMem_Free(w);
        if (!ok) {
            lcms2_raise("cannot store a translation");
            goto fail;
        }
    }
    Py_DECREF(seq);
    int ok = cmsWriteTag(h, (cmsTagSignature)sig, mlu);
    cmsMLUfree(mlu);
    if (!ok)
        return lcms2_raise("cannot write the text tag");
    Py_RETURN_NONE;

fail:
    Py_DECREF(seq);
    cmsMLUfree(mlu);
    return NULL;
}
