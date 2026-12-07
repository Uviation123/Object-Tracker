"""SIMULATED FMCW radar (modelled on the TI IWR6843, 60 GHz).

Nothing here talks to hardware. The radar is a software model: it generates the
signal a real chip would record and processes it the way the chip's firmware
does. A real TI driver can later replace it by implementing the same interface.
"""
