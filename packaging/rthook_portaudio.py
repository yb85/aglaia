"""Voice control in the Linux app: use the bundled PortAudio.

`sounddevice` asks `ctypes.util.find_library`, which looks only at the system's
libraries, so the app's own copy stayed unused where PortAudio is not installed.
The system's one keeps priority: it knows the computer's sound server."""

import ctypes.util
import os
import sys

_bundled = os.path.join(sys._MEIPASS, "libportaudio.so.2")
if os.path.isfile(_bundled):
    _system = ctypes.util.find_library

    def find_library(name):
        return _system(name) or (_bundled if name == "portaudio" else None)

    ctypes.util.find_library = find_library
