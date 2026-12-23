"""Old Chinese: extension point, NOT IMPLEMENTED.

Status when this was written (December 2026):

* Baxter & Sagart 2014 (https://sites.lsa.umich.edu/ocbaxtersagart/): machine-readable
  spreadsheet exists, but no licence statement was found, so it is neither vendored nor
  downloaded here. The PyPI package `yunpy` holds only their *Middle* Chinese
  transcription, not Old Chinese forms.
* Schuessler's "Minimal Old Chinese" table (https://doi.org/10.5281/zenodo.14567004) is
  recorded as CC0 by direct-phonology/rephon; not checked at the source. It is the most
  promising openly licensed starting point, but is a different reconstruction.

To add a source, return `Reading` objects (see `core`) with IPA segments. Old Chinese has
no 平上去入 tones (they are usually derived from final *-ʔ and *-s), so `Reading.tone`
would need to become optional.
"""

from __future__ import annotations


def readings(char: str) -> list:
    raise NotImplementedError(
        "Old Chinese is not implemented: no clearly licensed Baxter-Sagart data was found. "
        "See yayan/frontend/old_chinese.py."
    )
