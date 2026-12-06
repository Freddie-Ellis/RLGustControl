# Hand console for the PCB servo firmware (pcb.ino). Use this instead of the VS Code Serial Monitor, which has left
# the board deaf to commands (it does not raise DTR).
#
#   powershell -File src\hw\pcb\console.ps1            (COM10, 10 us nudges)
#   powershell -File src\hw\pcb\console.ps1 -Port COM8 -Step 5    (another laptop's port, 5 us nudges)
#
# Type any firmware command (C 5 1600, N ..., D, E, ?, T, h) and press Enter. After a C command:
#   +  / -     nudge that servo by Step us
#   ++ / --    nudge it by 5 x Step us
#   q          quit (the servos keep their last pulse)
# If the board stops answering, unplug and replug its USB.
param([string]$Port = "COM10", [int]$Step = 10)

$serial = New-Object System.IO.Ports.SerialPort $Port, 115200
$serial.DtrEnable = $true
$serial.NewLine = "`n"
$serial.Open()
Start-Sleep -Milliseconds 1000
$serial.DiscardInBuffer()

$channel = -1
$pulse = 0
$nudges = @{ "+" = $Step; "-" = -$Step; "++" = 5 * $Step; "--" = -5 * $Step }

try {
    Write-Host "PCB console on $Port. C <ch> <us> to move a servo (ch 0 = S1), then + / - to nudge. q quits."
    while ($true) {
        $line = (Read-Host "pcb").Trim()
        if ($line -eq "q") { break }
        if ($nudges.ContainsKey($line)) {
            if ($channel -lt 0) { Write-Host "Send a C <ch> <us> first."; continue }
            $pulse = [Math]::Min([Math]::Max($pulse + $nudges[$line], 500), 2500)
            $line = "C $channel $pulse"
            Write-Host "-> $line"
        }
        if ($line -match '^[Cc]\s+(\d+)\s+(\d+)$') { $channel = [int]$Matches[1]; $pulse = [int]$Matches[2] }
        $serial.WriteLine($line)
        Start-Sleep -Milliseconds 200
        $reply = $serial.ReadExisting()
        if ($reply) { Write-Host $reply.TrimEnd() } else { Write-Host "(no reply: check the port, or replug the USB)" }
    }
}
finally {
    $serial.Close()
}
