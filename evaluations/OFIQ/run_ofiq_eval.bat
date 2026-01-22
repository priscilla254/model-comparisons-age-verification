@echo off
REM Batch script to run OFIQ evaluation on research_outputs images
REM Outputs results to evaluations\OFIQ\ofiq_results.csv

setlocal

REM Get the script directory (evaluations\OFIQ)
set SCRIPT_DIR=%~dp0
REM Go up two levels to get project root
cd /d "%SCRIPT_DIR%..\.."

REM Default: process all images in research_outputs
if "%1"=="" (
    echo Running OFIQ evaluation on all images in research_outputs...
    python "%SCRIPT_DIR%run_ofiq_eval.py"
    goto :end
)

REM If folder specified, process that folder
if "%1"=="--folder" (
    if "%2"=="" (
        echo Error: --folder requires a folder path
        echo Usage: run_ofiq_eval.bat [--folder "model/ethnicity/gender"]
        exit /b 1
    )
    echo Running OFIQ evaluation on folder: research_outputs\%2
    python "%SCRIPT_DIR%run_ofiq_eval.py" --input_dir "research_outputs\%2"
    goto :end
)

REM If custom input directory specified
if "%1"=="--input_dir" (
    if "%2"=="" (
        echo Error: --input_dir requires a path
        exit /b 1
    )
    python "%SCRIPT_DIR%run_ofiq_eval.py" --input_dir "%2"
    goto :end
)

REM Pass all arguments through to Python script
python "%SCRIPT_DIR%run_ofiq_eval.py" %*

:end
endlocal
