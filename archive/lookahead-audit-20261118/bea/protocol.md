# Replay protocol

Fixed after reading BEA's three releases and before the first CLI audit. This is a retrospective demonstration with known releases.

- The series is the public estimate of U.S. real GDP growth in 2024 Q1, measured as the annualized percent change from the previous quarter. Use only the advance, second and third release. Quarter-end March 31 is event tick 0. Count calendar days after March 31. Treat release day as available by end of day Eastern time.
- The three release ticks are 25, 60 and 88. Run one controlled persistence adapter that copies the latest value in the rows it receives. Its target is the estimate that will be available one calendar day after issue. It provides no forecast of daily GDP.
- Issue at end of day April 26 (tick 26), after the advance release and before the second, and June 28 (tick 89), after all three releases. Fix horizon to one day for both comparisons; target ticks are 27 and 90.
- Expected observations at the first origin are one available row and two hidden revisions. The archive forecast should equal the third release, 1.4%, while the available-only forecast should equal the advance release, 1.6%. At the second origin all three rows are available and the two forecasts should both equal 1.4%. The latter origin is unexercised.
- Run the installed CLI with default tolerances and two fresh-process repeats per view. Preserve the JSON and verify the same command produces identical report bytes on a second run. This exercise checks dependence on revised input. It does not evaluate external forecasting systems, model accuracy or investment decisions.
