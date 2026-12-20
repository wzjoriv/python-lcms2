Measurement files (CGATS / IT8)
===============================

:class:`lcms2.CGATS` reads and writes the text format used by spectrophotometers and profiling tools.

.. code-block:: python

   it8 = lcms2.CGATS.load("measurements.txt")
   it8.columns                    # ['SAMPLE_ID', 'RGB_R', 'RGB_G', 'RGB_B', 'LAB_L', 'LAB_A', 'LAB_B']
   it8.patches                    # patch names
   L = it8.column("LAB_L")        # a numeric column as an ndarray
   it8.data                       # every column, as a dict
   it8["A1", "LAB_L"]             # one cell
   it8.properties["ORIGINATOR"]   # header keywords

Create one from columns and save it:

.. code-block:: python

   out = lcms2.CGATS.from_columns({"SAMPLE_ID": names, "LAB_L": L, "LAB_A": a, "LAB_B": b})
   out.save("out.txt")

Tables and bytes
----------------

``CGATS.from_bytes(data)`` and ``to_bytes()`` read and write the text without a file. A file can hold several
tables: ``len(it8)`` counts them, ``it8.select(n)`` makes table ``n`` current (``it8.table`` is its index) and
``it8.add_table()`` appends an empty one, to be declared with ``it8.define_table(columns, n_rows)``. ``get`` and
``set`` read and write a cell by patch name or index and column name or index:

.. code-block:: python

   it8 = lcms2.CGATS.from_bytes(out.to_bytes())
   it8.add_table()
   it8.define_table(["SAMPLE_ID", "X"], 2)
   it8.set(0, "X", 0.5)
   it8.select(0).get("A1", "LAB_L")

The :doc:`tutorial lesson <../tutorial/03_color_science/03_measurement/index>` compares measurements with computed colors.
