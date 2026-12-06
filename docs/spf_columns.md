# SPF mean-level column suffixes

The mean-level workbook stores the survey quarter in each row and appends a
suffix to the variable name to identify the period represented by each value.
These meanings follow the [Philadelphia Fed SPF documentation](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/spf-documentation.pdf), especially its section “File Structure: Column Header Nomenclature and Forecast Horizons” and its examples for quarterly horizons.

| Suffix | Type | Period represented |
| --- | --- | --- |
| `1` | Historical value | The quarter before the survey quarter (`t−1`). The documentation says this is the real-time historical value; forecasters may report a revision to the advance estimate. |
| `2` | Forecast / nowcast | The current survey quarter (`t`). |
| `3` | Forecast | One quarter after the survey quarter (`t+1`). |
| `4` | Forecast | Two quarters after the survey quarter (`t+2`). |
| `5` | Forecast | Three quarters after the survey quarter (`t+3`). |
| `6` | Forecast | Four quarters after the survey quarter (`t+4`). |
| `A` | Forecast | Annual-average value for the calendar year in which the survey is conducted. |
| `B` | Forecast | Annual-average value for the following calendar year. |
| `C` | Forecast | For TBILL/TBOND, annual-average value for the second calendar year after the survey year; this horizon was added beginning with the 2009 Q3 survey. |
| `D` | Forecast | For TBILL/TBOND, annual-average value for the third calendar year after the survey year; this horizon was added beginning with the 2009 Q3 survey. |

Annual horizons advance with the survey year, so the `A`–`D` columns refer to
different calendar years in different survey rows. Earlier TBILL/TBOND surveys
may not contain `C` and `D` because the annual horizon was extended in 2009 Q3.
