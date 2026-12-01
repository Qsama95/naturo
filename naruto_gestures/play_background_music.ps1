$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName PresentationCore, WindowsBase

$parentProcess = [Diagnostics.Process]::GetProcessById([int]$env:NARUTO_BGM_PARENT_PID)
$intro = Join-Path $env:NARUTO_BGM_DIR $env:NARUTO_BGM_INTRO
$otherTracks = @(
    Get-ChildItem -LiteralPath $env:NARUTO_BGM_DIR -Filter '*.mp3' -File |
        Where-Object { $_.Name -ne $env:NARUTO_BGM_INTRO } |
        Select-Object -ExpandProperty FullName
)
$player = New-Object System.Windows.Media.MediaPlayer
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(150)
$script:playlist = @()
$script:trackIndex = 0
$script:advance = $true
$script:failures = 0
$script:track = $null

function Play-NextTrack {
    if ($script:trackIndex -ge $script:playlist.Count) {
        $script:playlist = @($intro)
        if ($otherTracks.Count -gt 0) {
            $script:playlist += @(Get-Random -InputObject $otherTracks -Count $otherTracks.Count)
        }
        $script:trackIndex = 0
    }
    $script:track = $script:playlist[$script:trackIndex]
    $script:trackIndex++
    $player.Close()
    $player.Open([Uri]::new($script:track))
    $player.Volume = 0.30
    $player.Play()
}

$player.Add_MediaOpened({ $script:failures = 0 })
$player.Add_MediaEnded({ $script:advance = $true })
$player.Add_MediaFailed({
    param($sender, $failure)
    [Console]::Error.WriteLine("Could not play $script:track. $($failure.ErrorException.Message)")
    $script:failures++
    $script:advance = $true
})
$timer.Add_Tick({
    if ($parentProcess.HasExited -or $script:failures -gt $otherTracks.Count) {
        $timer.Stop()
        [Windows.Threading.Dispatcher]::CurrentDispatcher.InvokeShutdown()
    } elseif ($script:advance) {
        $script:advance = $false
        Play-NextTrack
    }
})

try {
    $timer.Start()
    [Windows.Threading.Dispatcher]::Run()
} finally {
    $timer.Stop()
    $player.Close()
    $parentProcess.Dispose()
}
