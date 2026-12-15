# Execute toute la chaine du projet dans le conteneur Docker (Windows PowerShell).
#
# Utilisation (depuis le dossier du projet) :
#     powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#
# La sortie de chaque etape est affichee a l'ecran et enregistree dans outputs\logs\.
# Duree totale : environ 30 minutes sur une machine a 4 coeurs (un peu plus sous OneDrive).

$ErrorActionPreference = "Continue"   # les messages de Docker/Spark sur stderr ne sont pas des erreurs
Set-Location $PSScriptRoot
$encodageInitial = $null
try {
  $encodageInitial = [Console]::OutputEncoding
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8   # accents des sorties Spark (UTF-8)
} catch { }
New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "outputs\logs") | Out-Null

function Lancer([string]$nom, [string]$commande) {
  Write-Host ""
  Write-Host ">>> $commande" -ForegroundColor Cyan
  $journal = Join-Path $PSScriptRoot "outputs\logs\$nom.log"
  $ecrivain = New-Object System.IO.StreamWriter($journal, $false, (New-Object System.Text.UTF8Encoding($false)))
  try {
    # cmd fusionne stdout et stderr : PowerShell ne recoit que du texte (pas d'ErrorRecord)
    cmd /c "$commande 2>&1" | ForEach-Object { Write-Host $_; $ecrivain.WriteLine($_) }
    $code = $LASTEXITCODE
  } finally {
    $ecrivain.Close()
  }
  if ($code -ne 0) { throw "Echec de l'etape '$nom' (code $code) - voir $journal" }
}

$executer = "docker compose run --rm -T spark"
try {
  Lancer "00_build"               "docker compose build"
  Lancer "00_schema_architecture" "$executer python3 src/00_schema_architecture.py"
  Lancer "01_exploration"         "$executer spark-submit src/01_exploration.py"
  Lancer "02_preparation"         "$executer spark-submit src/02_preparation.py"
  Lancer "03_regression"          "$executer spark-submit src/03_regression.py"
  Lancer "04_congestion"          "$executer spark-submit src/04_congestion.py"
  Lancer "06_streaming"           "$executer spark-submit src/06_streaming.py --avec-simulateur --jours 60 --intervalle 0.5"
  Lancer "07_evaluation_streaming" "$executer spark-submit src/07_evaluation_streaming.py"
  Write-Host ""
  Write-Host "Termine : resultats dans outputs\ (figures, metriques, modeles, streaming, logs)" -ForegroundColor Green
} finally {
  if ($null -ne $encodageInitial) { try { [Console]::OutputEncoding = $encodageInitial } catch { } }
}
