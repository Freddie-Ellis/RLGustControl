"""The wind tunnel test: the run plan, the actuator schedules, the three devices and the open-loop recorder.

    day.py        where a test day's files live (plan, actuator CSVs, recorded data)
    plan.py       the day plan's Run matrix
    schedule.py   one actuator CSV per run, generated from the Run matrix: what the recorder plays
    devices.py    the alpha stand (Arduino, serial), the PCB (pressures, servos) and the DAQ (load cell), with mocks
    recorder.py   records every device all day and plays the runs, with pause / resume / abort

No Qt here: src/ui/tabs/tunnel_tab.py shows it and launches it.
"""
