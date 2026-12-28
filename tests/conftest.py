import os

# Run the tests without opening windows (also where there is no display)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
