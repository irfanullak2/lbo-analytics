import torch
import torch.nn as nn


class DifferentiableLBOEngine(nn.Module):
    def __init__(self, tax_rate=0.25, mandatory_amort_pct=0.05, solver_steps=10):
        super().__init__()
        self.tax_rate = tax_rate
        self.mandatory_amort_pct = mandatory_amort_pct
        self.solver_steps = solver_steps

    def forward(self, entry_ebitda, entry_multiple, exit_multiple,
                initial_debt_multiple, interest_rate, ebitda_forecast,
                capex_forecast, nwc_change_forecast, da_forecast,
                return_diagnostics=False, return_annual=False):
        if self.solver_steps < 1:
            raise ValueError('solver_steps must be positive')
        years = ebitda_forecast.shape[1]
        if years < 1:
            raise ValueError('At least one forecast year is required')
        purchase_price = entry_ebitda * entry_multiple
        initial_debt = entry_ebitda * initial_debt_multiple
        initial_equity = torch.clamp(purchase_price - initial_debt, min=1e-4)
        debt_balance = initial_debt
        cash_balance = torch.zeros_like(initial_debt)
        total_operating_shortfall = torch.zeros_like(initial_debt)
        total_mandatory_shortfall = torch.zeros_like(initial_debt)
        annual = []

        def ratio(numerator, denominator):
            positive = denominator > 0
            safe = torch.where(positive, denominator, torch.ones_like(denominator))
            return torch.where(positive, numerator / safe, torch.full_like(numerator, float('nan')))

        for t in range(years):
            ebitda = ebitda_forecast[:, t]
            da = da_forecast[:, t]
            capex = capex_forecast[:, t]
            change_nwc = nwc_change_forecast[:, t]
            ebit = ebitda - da
            beginning_debt = debt_balance
            beginning_cash = cash_balance
            interest_expense = beginning_debt * interest_rate
            for _ in range(self.solver_steps):
                # Record the interest actually used in this cash-flow iteration.
                interest_used = interest_expense
                ebt = ebit - interest_used
                taxes = torch.clamp(ebt * self.tax_rate, min=0.0)
                net_income = ebt - taxes
                free_cash_flow = net_income + da - capex - change_nwc
                mandatory_required = torch.minimum(beginning_debt, initial_debt * self.mandatory_amort_pct)
                available_cash = torch.clamp(cash_balance + free_cash_flow, min=0.0)
                mandatory_paydown = torch.minimum(mandatory_required, available_cash)
                mandatory_shortfall = torch.clamp(mandatory_required - mandatory_paydown, min=0.0)
                remaining_fcf = torch.clamp(available_cash - mandatory_paydown, min=0.0)
                optional_sweep = torch.minimum(torch.clamp(beginning_debt - mandatory_paydown, min=0.0), remaining_fcf)
                ending_debt = torch.clamp(beginning_debt - mandatory_paydown - optional_sweep, min=0.0)
                interest_expense = ((beginning_debt + ending_debt) / 2.0) * interest_rate

            operating_shortfall = torch.clamp(-(cash_balance + free_cash_flow), min=0.0)
            total_operating_shortfall = total_operating_shortfall + operating_shortfall
            total_mandatory_shortfall = total_mandatory_shortfall + mandatory_shortfall
            cash_balance = torch.clamp(cash_balance + free_cash_flow - mandatory_paydown - optional_sweep, min=0.0)
            debt_balance = ending_debt
            if return_annual:
                cfads = free_cash_flow + interest_used
                scheduled_service = interest_used + mandatory_required
                row = {
                    'EBITDA': ebitda, 'DA': da, 'EBIT': ebit,
                    'Interest_Expense': interest_used, 'EBT': ebt,
                    'Taxes': taxes, 'Net_Income': net_income,
                    'CapEx': capex, 'Delta_NWC': change_nwc,
                    'Free_Cash_Flow': free_cash_flow,
                    'Beginning_Debt': beginning_debt,
                    'Mandatory_Required': mandatory_required,
                    'Mandatory_Paid': mandatory_paydown,
                    'Optional_Repayment': optional_sweep,
                    'Ending_Debt': ending_debt,
                    'Beginning_Cash': beginning_cash, 'Ending_Cash': cash_balance,
                    'Operating_Shortfall': operating_shortfall,
                    'Mandatory_Shortfall': mandatory_shortfall,
                    'CFADS': cfads, 'Scheduled_Debt_Service': scheduled_service,
                    'DSCR': ratio(cfads, scheduled_service),
                    'Interest_Coverage': ratio(ebit, interest_used),
                    'Ending_Leverage': ratio(ending_debt, ebitda),
                    'Interest_Solver_Residual': (interest_expense - interest_used).abs(),
                }
                annual.append({key: value.detach() for key, value in row.items()})

        final_ebitda = ebitda_forecast[:, -1]
        exit_ev = final_ebitda * exit_multiple
        exit_equity = torch.clamp(exit_ev - debt_balance + cash_balance, min=0.0)
        moic = exit_equity / initial_equity
        irr = moic.pow(1.0 / years) - 1.0
        diagnostics = {
            'Initial_Debt': initial_debt.detach(),
            'Remaining_Debt': debt_balance.detach(),
            'Accumulated_Cash': cash_balance.detach(),
            'Exit_Equity': exit_equity.detach(),
            'Operating_Shortfall': total_operating_shortfall.detach(),
            'Mandatory_Shortfall': total_mandatory_shortfall.detach(),
            'Financial_Distress': ((total_operating_shortfall > 1e-5) | (total_mandatory_shortfall > 1e-5)).detach(),
        }
        distress = diagnostics['Financial_Distress']
        irr = torch.where(distress, torch.full_like(irr, float('nan')), irr)
        moic = torch.where(distress, torch.full_like(moic, float('nan')), moic)
        if return_annual:
            # Keep the existing scalar diagnostics contract intact.
            return irr, moic, diagnostics, annual
        if return_diagnostics:
            return irr, moic, diagnostics
        return irr, moic
