# Statutory trading charges: sources and notes

`configs/cost_schedule.csv` lists dated statutory charges on Indian equity trades. Rates are fractions of the value traded. Side `both` means the rate is charged on each of the buy and the sell leg. In the study, the cost floor for a trade in a given month is the average of the buy-side and sell-side charges in force on that date; the cost charged is the larger of this floor and the scenario cost of the tier (`configs/default.yaml`).

## Confidence labels (column `confidence`)

- VERIFIED: rate and date taken from a primary exchange or regulator document (an NSE circular, or a SEBI notification reproduced in an NSE circular). NSE circulars quote the Finance Act rate tables, so they are treated as primary for rate and date.
- SECONDARY: notices of other exchanges (Calcutta Stock Exchange), the SEBI Bulletin table reproduced in an academic paper, the NSE investor page or a re-published gazette text.

A note in parentheses after the label says what was and was not seen for that row. Levels whose start date could not be documented are left out of the schedule.

## Sources

- NSE circulars, https://nsearchives.nseindia.com/content/circulars/: NSE/FATAX/20990 (12 Jun 2012), 23500 (24 May 2013), 27711 (29 Sep 2014), 32385 (16 May 2016), 56235 (1 Apr 2023), 63809 (9 Sep 2024), 73524 (31 Mar 2026); NSE/FA/40632 (2 Apr 2019), 44514 (29 May 2020), 45147, 46225, 46730 (18 Dec 2020), 47844, 49088, 49796, 51855, 56129 (24 Mar 2023), 61137 (14 Mar 2024), 64232 (27 Sep 2024), 73061 (27 Feb 2026).
- Calcutta Stock Exchange notices of 27 May 2005 and 29 May 2006 (Finance Acts 2005 and 2006 securities transaction tax tables).
- SEBI circular MRD/DoP/SE/Cir-28/2004 (23 Aug 2004, implementation of the securities transaction tax); SEBI (Payment of Fees and Mode of Payment) (Amendment) Regulations 2017; SEBI fee schedule pages.
- Press Information Bureau release of 30 Jun 2020 on the start of uniform stamp duty.
- NSE investor page on stamp duty and the SEBI turnover fee.
- SEBI Bulletin table on the securities transaction tax (March 2012), as reproduced in MPRA paper 40165.

The Finance Acts and Schedule I of the Indian Stamp Act were not consulted directly; their rates are taken from the exchange circulars above, which quote them.

## Schedule

- Securities transaction tax on delivery trades: 0.075% on each side from 1 Oct 2004, 0.1% from 1 Jun 2005, 0.125% from 1 Jun 2006 and 0.1% from 1 Jul 2012, unchanged to 2026.
- Securities transaction tax on futures (sell side): 0.01% from 1 Oct 2004, 0.0133% from 1 Jun 2005, 0.017% from 1 Jun 2006, 0.01% from 1 Jun 2013, 0.0125% from 1 Apr 2023, 0.02% from 1 Oct 2024 and 0.05% from 1 Apr 2026. The 2004 to 2006 futures rates rest on the SEBI Bulletin table only (SECONDARY).
- Stamp duty (buyer): 0.015% on delivery and 0.002% on futures from 1 Jul 2020, when a uniform national rate replaced state duties.
- NSE transaction charges: from 1 Jan 2021, at the first (highest) slab where charges were slabbed by volume until 30 Sep 2024; flat afterwards.
- SEBI turnover fee: Rs 15 per crore from 1 Apr 2017, Rs 10 from 1 Apr 2019, a 50% concession from 1 Jun 2020 to 31 Mar 2021, Rs 10 from 1 Apr 2021.

## Known gaps

1. Before October 2004 no trade-level statutory charge is recorded; the schedule has a zero securities transaction tax from 1993 as a placeholder, so before 2004 only the scenario costs apply.
2. State stamp duties before July 2020 and NSE transaction charges before 2021 are not included, because their rates or start dates could not be documented. The floor is therefore lower than the true charges in those years.
3. The SEBI turnover fee before April 2017 is not included; the earlier fee schedule was not a clean per-trade rate.
4. Goods and services tax on brokerage and exchange charges, brokerage, depository charges, the NSE investor protection fund contribution and market impact are not part of the statutory floor; they are covered by the scenario costs.
5. All exchange charges are those of the National Stock Exchange.

## Conflicting sources

- Futures transaction tax in 2008: the Finance Act 2008 re-enacted the 0.017% futures rate as a separate entry; the rate did not change.
- Stamp duty start date: some secondary sources give 1 Jan or 1 Apr 2020; the Press Information Bureau release states that implementation was deferred to 1 Jul 2020, which is used.
- SEBI turnover fee of 2019: one exchange notice collects it from 3 Apr 2019; the regulation is in force from 1 Apr 2019, which is used.
- The NSE circular of 27 Sep 2024 is cited by some sources as NSE/FA/64323; the circular used here is numbered NSE/FA/64232.
