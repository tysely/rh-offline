param(
    [Parameter(Mandatory)][string] $RunDirectory,
    [string[]] $Board = @('big', 'small')
)
# rhoffline card: open each board SVG in CorelDRAW, set the usable page (mm), place the stones at their SVG
# coordinates, save native CDR (board_candidate.cdr), REOPEN it and export every shape for measurement
# (reopened_cdr_stones.csv, corel_reopen.json). The reopened documents are LEFT OPEN (owner ruling r053, 2026-11-26).
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $RunDirectory).Path
$app = New-Object -ComObject 'CorelDRAW.Application'
$app.Visible = $true
function Get-Leaves($shapes) {
    foreach ($i in 1..$shapes.Count) {
        $s = $shapes.Item($i)
        if ($s.Type -eq 7) { Get-Leaves $s.Shapes } else { $s }
    }
}
foreach ($key in $Board) {
    $folder = Join-Path $root $key
    $summary = Get-Content -LiteralPath (Join-Path $folder 'build_summary.json') -Raw | ConvertFrom-Json
    $width = [double]$summary.board_mm[0]; $height = [double]$summary.board_mm[1]
    $rows = Import-Csv -LiteralPath (Join-Path $folder 'final_stones.csv')
    $xs = $rows | ForEach-Object { [double]$_.x_mm }; $ys = $rows | ForEach-Object { [double]$_.y_mm }
    $lox = ($xs | Measure-Object -Minimum).Minimum - 1.55; $hix = ($xs | Measure-Object -Maximum).Maximum + 1.55
    $loy = ($ys | Measure-Object -Minimum).Minimum - 1.55; $hiy = ($ys | Measure-Object -Maximum).Maximum + 1.55
    $output = Join-Path $folder 'board_candidate.cdr'
    if (Test-Path -LiteralPath $output) { throw "Refusing to overwrite $output; use a fresh run." }
    $doc = $app.OpenDocument((Join-Path $folder 'final_board.svg'))
    try {
        $doc.Unit = 3; $doc.Rulers.HUnits = 3; $doc.Rulers.VUnits = 3
        $doc.DrawingOriginX = 0; $doc.DrawingOriginY = 0
        $doc.ActivePage.SetSize($width, $height)
        if ($doc.ActivePage.Shapes.Count -ne 1) { throw "Unexpected top-level shape count in $key SVG import." }
        $leaves = @(Get-Leaves $doc.ActivePage.Shapes)
        if ($leaves.Count -ne $rows.Count) { throw "Imported $($leaves.Count) shapes, expected $($rows.Count)." }
        $group = $doc.ActivePage.Shapes.Item(1)
        $group.CenterX = ($lox + $hix) / 2
        $group.CenterY = $height - ($loy + $hiy) / 2
        $options = $app.CreateStructSaveAsOptions()
        $options.Filter = 1795
        $options.Overwrite = $false
        $doc.SaveAs([string]$output, $options)
    } finally {
        $doc.Dirty = $false
        $doc.Close()          # the temporary SVG import; the saved CDR is reopened below and left open
    }
    $re = $app.OpenDocument($output)
    $re.Unit = 3
    $page = $re.ActivePage
    $out = foreach ($s in @(Get-Leaves $page.Shapes)) {
        $hex = ''
        try { $hex = $s.Fill.UniformColor.HexValue } catch { }
        [pscustomobject]@{ x_mm = $s.CenterX; y_mm = $height - $s.CenterY; width_mm = $s.SizeWidth;
                           height_mm = $s.SizeHeight; type = $s.Type; fill = $hex }
    }
    $out | Export-Csv -LiteralPath (Join-Path $folder 'reopened_cdr_stones.csv') -NoTypeInformation -Encoding utf8
    [ordered]@{ version = $app.Version; cdr = $output; sha256 = (Get-FileHash -LiteralPath $output).Hash.ToLowerInvariant();
                ruler_unit_codes = @($re.Rulers.HUnits, $re.Rulers.VUnits); pages = $re.Pages.Count;
                page_mm = @($page.SizeWidth, $page.SizeHeight); circle_count = @($out).Count; left_open = $true;
                owner_visual_acceptance = 'PENDING' } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'corel_reopen.json') -Encoding utf8
    $re.Dirty = $false
    Write-Output "$key CDR saved, reopened and left open: $(@($out).Count) shapes, page $($page.SizeWidth) x $($page.SizeHeight) mm"
}
