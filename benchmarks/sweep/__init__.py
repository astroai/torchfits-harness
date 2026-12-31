"""Read any FITS files with torchfits, change copies of them, and say what is wrong.

Examples::

    pixi run sweep-fetch --most 1                 # real files of up to 1 MB
    pixi run sweep -j 4 --deep --out new.jsonl    # all that was fetched
    pixi run sweep ~/data --times                 # files of your own
    pixi run sweep -j 4 --deep --against old.jsonl

The tests of the corpus know their files. This takes files that nobody has looked at, and
lists everything that is odd. Each file is read in a process of its own, so that a crash or
an endless read is a finding as well. ``--against`` compares with an earlier ``--out``, for
example that of the torchfits before.

What counts as the truth is not another reader where that can be avoided. The cells of a
table are taken from the bytes with NumPy, by the rules of the FITS standard, and so are the
pixels of an image (:mod:`benchmarks.sweep.truth`). astropy says where the HDUs are. CFITSIO
(through fitsio) unpacks what is compressed. ``--deep`` also reads parts and rows by
conditions, changes and copies files, asks fitsverify about them, and runs the commands of
``torchfits`` over them.

A line of ``--out`` is one finding: the file, the HDU, a short name for the kind of finding,
and the details. ``time`` lines have the milliseconds that each library takes to read all of
a file, its headers, and small parts of it, opened anew each time
(:mod:`benchmarks.sweep.times`). ``done`` lines have the torchfits that looked at a file.
"""
