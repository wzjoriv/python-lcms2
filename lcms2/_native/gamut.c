/* Gamut boundary descriptors (cmsGBD*): build from Lab points, test Lab points.
 *
 * The descriptor is immutable once computed, so containment tests run without the GIL and may
 * run on several threads at once.
 */
#include "common.h"

#include <math.h>

#define GBD_FLAGS (NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED)
#define GBD_HUES 16
#define GBD_AXIS_EPS 1e-3
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void
free_gbd(PyObject *c)
{
    cmsGBDFree(PyCapsule_GetPointer(c, LCMS2_CAPSULE_GAMUT));
}

/* A float64 (..., 3) array (new reference) or NULL. */
static PyArrayObject *
lab_array(PyObject *obj)
{
    PyArrayObject *a = (PyArrayObject *)PyArray_FROMANY(obj, NPY_DOUBLE, 1, 0, GBD_FLAGS);
    if (a == NULL)
        return NULL;
    if (PyArray_DIM(a, PyArray_NDIM(a) - 1) != 3) {
        PyErr_Format(PyExc_ValueError, "Lab values must have a last axis of length 3, got %zd",
                     (Py_ssize_t)PyArray_DIM(a, PyArray_NDIM(a) - 1));
        Py_DECREF(a);
        return NULL;
    }
    return a;
}

static PyObject *
py_gamut_new(PyObject *self, PyObject *arg)
{
    (void)self;
    PyArrayObject *a = lab_array(arg);
    if (a == NULL)
        return NULL;
    npy_intp n = PyArray_SIZE(a) / 3;
    if (n < 1) {
        Py_DECREF(a);
        PyErr_SetString(PyExc_ValueError, "a gamut needs at least one Lab point");
        return NULL;
    }
    lcms2_clear_error();
    cmsHANDLE g = cmsGBDAlloc(NULL);
    if (g == NULL) {
        Py_DECREF(a);
        return lcms2_raise("cannot allocate the gamut descriptor");
    }
    const double *p = PyArray_DATA(a);
    int ok = 1;
    double lo = INFINITY, hi = -INFINITY;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp i = 0; i < n && ok; i++) {
        cmsCIELab lab = {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
        if (isfinite(lab.L) && isfinite(lab.a) && isfinite(lab.b)) {
            ok = cmsGDBAddPoint(g, &lab);
            lo = fmin(lo, lab.L);
            hi = fmax(hi, lab.L);
        }
    }
    /* The pole sectors split by hue, so put the gray ends in every hue direction. */
    for (int k = 0; k < GBD_HUES && ok && lo <= hi; k++) {
        double h = (k + 0.5) * 2.0 * M_PI / GBD_HUES;
        cmsCIELab top = {hi, GBD_AXIS_EPS * cos(h), GBD_AXIS_EPS * sin(h)};
        cmsCIELab bottom = {lo, top.a, top.b};
        ok = cmsGDBAddPoint(g, &top) && cmsGDBAddPoint(g, &bottom);
    }
    if (ok)
        ok = cmsGDBCompute(g, 0);
    Py_END_ALLOW_THREADS
    Py_DECREF(a);
    if (!ok) {
        cmsGBDFree(g);
        return lcms2_raise("cannot compute the gamut boundary");
    }
    PyObject *cap = PyCapsule_New(g, LCMS2_CAPSULE_GAMUT, free_gbd);
    if (cap == NULL)
        cmsGBDFree(g);
    return cap;
}

static PyObject *
py_gamut_contains(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *cap, *obj;
    if (!PyArg_ParseTuple(args, "OO:gamut_contains", &cap, &obj))
        return NULL;
    cmsHANDLE g = PyCapsule_GetPointer(cap, LCMS2_CAPSULE_GAMUT);
    if (g == NULL)
        return NULL;
    PyArrayObject *a = lab_array(obj);
    if (a == NULL)
        return NULL;
    int nd = PyArray_NDIM(a) - 1;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(nd, PyArray_DIMS(a), NPY_BOOL);
    if (out == NULL) {
        Py_DECREF(a);
        return NULL;
    }
    npy_intp n = PyArray_SIZE(a) / 3;
    const double *p = PyArray_DATA(a);
    npy_bool *o = PyArray_DATA(out);
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp i = 0; i < n; i++) {
        cmsCIELab lab = {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
        int finite = isfinite(lab.L) && isfinite(lab.a) && isfinite(lab.b);
        o[i] = finite && cmsGDBCheckPoint(g, &lab) ? NPY_TRUE : NPY_FALSE;
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(a);
    return (PyObject *)out;
}

PyMethodDef lcms2_gamut_methods[] = {
    {"gamut_new", py_gamut_new, METH_O,
     "gamut_new(lab, /) -> capsule\n\nGamut boundary descriptor of (..., 3) Lab points."},
    {"gamut_contains", py_gamut_contains, METH_VARARGS,
     "gamut_contains(gamut, lab) -> ndarray\n\nBoolean array: which (..., 3) Lab points are inside."},
    {NULL, NULL, 0, NULL},
};
