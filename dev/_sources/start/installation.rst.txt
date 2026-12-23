Installation
============

.. tab-set::
   :sync-group: installer

   .. tab-item:: pip
      :sync: pip

      .. code-block:: bash

         pip install python-lcms2
         pip install "python-lcms2[plot]"     # adds matplotlib for colormap export

   .. tab-item:: uv
      :sync: uv

      .. code-block:: bash

         uv add python-lcms2
         uv add "python-lcms2[plot]"          # adds matplotlib for colormap export

   .. tab-item:: Pyodide
      :sync: pyodide

      .. code-block:: python

         import micropip
         await micropip.install("python-lcms2")

      This needs Pyodide 314 or newer (Python 3.14); older versions cannot read the wheel's
      ``pyemscripten`` platform tag. The wheel comes from PyPI and is also attached to each
      `GitHub release <https://github.com/wzjoriv/python-lcms2/releases>`_.

Wheels are published on PyPI for:

- CPython 3.10 and later, including the free-threaded 3.14t and 3.15t builds, on Windows (x86-64, 32-bit, and
  ARM64 from 3.11), Linux (glibc and musl, x86-64 and ARM64) and macOS (Intel and Apple silicon).
- PyPy 3.11 on Linux and macOS (x86-64 and ARM64) and Windows (x86-64).
- Pyodide 314 and newer (see above).

Elsewhere pip builds from the source distribution, which needs a C compiler. NumPy (2.0+) is the only runtime
dependency. LittleCMS is compiled into the extension; nothing else needs to be installed.

python-lcms2 is released under the MIT license, like the LittleCMS it bundles.

.. note::

   On Windows, close every Python process that has ``lcms2`` loaded (scripts, notebooks, REPLs) before
   upgrading with pip: Windows locks the loaded extension. If an upgrade fails half-way, run
   ``pip install --force-reinstall python-lcms2``.

Check what you got:

.. code-block:: python

   >>> import lcms2
   >>> lcms2.__version__, lcms2.get_version()   # package, bundled LittleCMS
   ('0.10.2', '2.20')

From source
-----------

A C compiler is required:

.. tab-set::
   :sync-group: os

   .. tab-item:: Windows
      :sync: windows

      Install the Visual Studio Build Tools with the "Desktop development with C++" workload (MSVC).

   .. tab-item:: macOS
      :sync: macos

      .. code-block:: bash

         xcode-select --install

   .. tab-item:: Linux
      :sync: linux

      .. code-block:: bash

         sudo apt install build-essential       # Debian/Ubuntu; gcc or clang on other distributions

Then:

.. tab-set::
   :sync-group: installer

   .. tab-item:: pip
      :sync: pip

      .. code-block:: bash

         git clone --recurse-submodules https://github.com/wzjoriv/python-lcms2.git
         cd python-lcms2
         pip install -e ".[dev]"

   .. tab-item:: uv
      :sync: uv

      .. code-block:: bash

         git clone --recurse-submodules https://github.com/wzjoriv/python-lcms2.git
         cd python-lcms2
         uv pip install -e ".[dev]"
