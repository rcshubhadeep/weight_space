# Run from the repository root in Windows PowerShell 5.1.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$report = Get-Content results/2026-11-25/boolq_sst2_composition.json -Raw | ConvertFrom-Json
$dest = New-Item -Type Directory -Force docs/figures
function New-Plot($title, $ylabel) {
    $c = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
    $c.Width = 1080
    $c.Height = 555
    $c.BackColor = 'White'
    $area = $c.ChartAreas.Add('plot')
    $area.AxisX.MajorGrid.Enabled = $false
    $area.AxisY.MajorGrid.LineColor = 'Gainsboro'
    $area.AxisY.Title = $ylabel
    foreach ($axis in @($area.AxisX, $area.AxisY)) {
        $axis.LabelStyle.Font = New-Object Drawing.Font('Segoe UI', 11)
        $axis.TitleFont = New-Object Drawing.Font('Segoe UI', 12)
        $axis.LineColor = 'Gray'
    }
    $t = $c.Titles.Add($title)
    $t.Font = New-Object Drawing.Font('Segoe UI Semibold', 20)
    $leg = $c.Legends.Add('key')
    $leg.Docking = 'Top'
    $leg.Alignment = 'Center'
    $leg.Font = New-Object Drawing.Font('Segoe UI', 12)
    return $c
}
function Add-Measure($chart, $name, $type, $color) {
    $s = $chart.Series.Add($name)
    $s.ChartType = $type
    $s.Color = [Drawing.ColorTranslator]::FromHtml($color)
    $s.Font = New-Object Drawing.Font('Segoe UI Semibold', 11)
    return $s
}
$chart = New-Plot 'How much does each edit change validation accuracy?' 'Accuracy change (percentage points)'
$chart.ChartAreas[0].AxisY.Minimum = -8
$chart.ChartAreas[0].AxisY.Maximum = 16
$chart.ChartAreas[0].AxisY.Interval = 4
$chart.ChartAreas[0].AxisX.Crossing = 0
$chart.ChartAreas[0].AxisX.IsLabelAutoFit = $false
$chart.ChartAreas[0].AxisX.LabelStyle.IsEndLabelVisible = $true
$chart.ChartAreas[0].AxisX.IsStartedFromZero = $true
foreach ($task in @('boolq','sst2')) {
    $v = $report.validation.$task
    $name,$color = if ($task -eq 'boolq') { 'BoolQ','#21658a' } else { 'SST-2','#af532c' }
    $s = Add-Measure $chart $name 'Column' $color
    $s.IsValueShownAsLabel = $true
    $ids = @('boolq_only','sst2_only','sum','selected')
    $labels = @('BoolQ edit','SST-2 edit','Full-strength sum','Selected merge')
    for ($i=0;$i -lt $ids.Count;$i++) {
        $key = $ids[$i]
        $delta = 100*($v.correct.$key-$v.correct.base)/$v.prompts
        $p = $s.Points.AddXY($i+1,$delta)
        $s.Points[$p].AxisLabel = $labels[$i]
        $s.Points[$p].Label = $delta.ToString('+0.0;-0.0;0.0')
    }
}
$chart.SaveImage((Join-Path $dest.FullName 'composition-validation.png'),'Png')
$chart.Dispose()

$chart = New-Plot 'Calibration accuracy as the BoolQ edit grows' 'Calibration accuracy (%)'
$area = $chart.ChartAreas[0]
$area.AxisX.Title = 'BoolQ coefficient (SST-2 coefficient fixed at 1)'
$area.AxisX.Minimum = 0
$area.AxisX.Maximum = 1
$area.AxisX.Interval = 0.25
$area.AxisY.Minimum = 55
$area.AxisY.Maximum = 95
$area.AxisY.Interval = 10
foreach ($task in @('boolq','sst2')) {
    $v = $report.calibration.$task
    $name,$color = if ($task -eq 'boolq') { 'BoolQ','#21658a' } else { 'SST-2','#af532c' }
    $s = Add-Measure $chart $name 'Line' $color
    $s.BorderWidth = 4
    $s.MarkerStyle = if ($task -eq 'boolq') {'Circle'} else {'Diamond'}
    $s.MarkerSize = 11
    foreach ($a in @('0.0','0.25','0.5','0.75','1.0')) {
        $key = "($a, 1.0)"
        $p = $s.Points.AddXY([double]::Parse($a,[cultureinfo]::InvariantCulture),100*$v.correct.$key/$v.prompts)
        if ($a -eq '0.25') {$s.Points[$p].MarkerSize = 17}
    }
}
$chart.SaveImage((Join-Path $dest.FullName 'composition-calibration.png'),'Png')
$chart.Dispose()
