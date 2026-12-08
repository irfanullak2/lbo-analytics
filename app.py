import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from pathlib import Path
from src.predictor_experiment import load_models, compare_models, calculate_lbo_returns
import torch
from io import BytesIO
from src.upload_data_loader import create_upload_template, read_uploaded_file, prepare_uploaded_inputs
from src.predictor_experiment import predict_persistence, predict_ridge, predict_lstm
from src.lbo_scoring import calculate_fit_score

st.set_page_config(page_title='LBO Analytics', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container {padding-top: 1.5rem; padding-bottom: 1.5rem; max-width: 1600px;}
[data-testid="stMetric"] {background: #131B2B; border: 1px solid #293548; border-radius: 10px; padding: 10px;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
</style>''', unsafe_allow_html=True)
ROOT = Path(__file__).resolve().parent
BLUE, SLATE, GREEN = '#3B82F6', '#94A3B8', '#10B981'

@st.cache_resource
def get_models():
    return load_models()

@st.cache_data
def get_candidates():
    return pd.read_csv(ROOT / 'Data/processed/experiment/screened_lbo_candidates.csv', dtype={'Ticker': str})

@st.cache_data
def get_universe():
    eligible = pd.read_csv(ROOT / 'Data/processed/experiment/categorized_universe.csv', dtype={'Ticker': str})
    rejected = pd.read_csv(ROOT / 'Data/processed/experiment/rejected_companies.csv', dtype={'Ticker': str})
    return eligible, rejected

def percent_points(v, places=1):
    return 'N/A' if v is None or not np.isfinite(v) else compact(v, places) + '%'

def additional_metrics(history):
    h = history.sort_index()
    recent = h.tail(4)
    revenue = float(recent['Revenue'].sum())
    ebitda = float(recent['EBITDA'].sum())
    # Use only consecutive calendar quarters for annual comparisons.
    quarters = h.index.to_period('Q').asi8
    consecutive = len(quarters) >= 8 and np.all(np.diff(quarters) == 1)
    first = float(h.head(4)['Revenue'].sum())
    years = (len(h)-4)/4
    cagr = ((revenue/first)**(1/years)-1)*100 if consecutive and first>0 and revenue>0 and years>0 else np.nan
    margins = h.loc[h['Revenue']>0, 'EBITDA'] / h.loc[h['Revenue']>0, 'Revenue'] * 100
    return {'LTM_Revenue_M': revenue, 'LTM_EBITDA_M': ebitda,
            'EBITDA_Margin_Pct': ebitda/revenue*100 if revenue>0 else np.nan,
            'LBO_Fit_Score': np.nan, 'Cash_Conversion_Pct': (ebitda-float(recent['CapEx'].sum()))/ebitda*100 if ebitda>0 else np.nan,
            'Rev_CAGR_Pct': cagr, 'Margin_Volatility_Pct': float(margins.std(ddof=0)) if len(margins)>1 else np.nan}

def money(v):
    return 'N/A' if v is None or not np.isfinite(v) else f'${v:,.2f}M'

def pct(v):
    return 'N/A' if v is None or not np.isfinite(v) else f'{v:.2%}'

def compact(v, places=1):
    return 'N/A' if v is None or not np.isfinite(v) else f'{v:.{places}f}'.rstrip('0').rstrip('.')

def leverage(v):
    return 'N/A' if v is None or not np.isfinite(v) else compact(v, 2) + 'x'

def multiple(v):
    return 'N/A' if v is None or not np.isfinite(v) else f'{v:.2f}x'

def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)

def valid(r):
    return (not r['Warnings'] and r['Diagnostics'] is not None
            and not r['Diagnostics']['Financial_Distress']
            and r['IRR'] is not None and r['MOIC'] is not None
            and np.isfinite(r['IRR']) and np.isfinite(r['MOIC']))

def status(r):
    if r.get('Status') == 'Rejected':
        return 'Forecast rejected'
    if r['Diagnostics'] is None:
        return 'Forecast rejected'
    if r['Diagnostics']['Financial_Distress']:
        return 'Financial distress'
    return 'Passed' if valid(r) else 'Unavailable'

def show_status(r):
    if valid(r):
        st.success('Forecast and financial feasibility checks passed.')
    else:
        st.error(f'{status(r)} — valuation withheld.')
        for warning in r['Warnings']:
            st.caption(warning)

def bars(df, category, value, series=None, order=None):
    base = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(category+':N', sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(value+':Q', title='USD millions' if value=='Value' else 'Companies', axis=alt.Axis(format=',.2f' if value=='Value' else ',.0f')),
        tooltip=[alt.Tooltip(c+':Q', format=',.2f' if value != 'Count' else ',.0f') if c == value else alt.Tooltip(c+':N') for c in df.columns])
    if series:
        base = base.encode(xOffset=series+':N', color=alt.Color(series+':N', scale=alt.Scale(domain=['Ridge','LSTM','Persistence'], range=[SLATE,BLUE,GREEN]), title=None))
    else:
        base = base.encode(color=alt.value(BLUE))
    st.altair_chart(base.properties(height=260), width='stretch')

def lines(df, x, order=None, temporal=False):
    long = df.melt(id_vars=x, var_name='Metric', value_name='Value')
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X(x+(':T' if temporal else ':N'), sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Value:Q', title='USD millions', axis=alt.Axis(format=',.2~f')),
        color=alt.Color('Metric:N', scale=alt.Scale(domain=['Revenue','EBITDA'], range=[BLUE,GREEN]), title=None),
        tooltip=[x,'Metric',alt.Tooltip('Value:Q',format=',.2f')])
    st.altair_chart(chart.properties(height=290), width='stretch')

candidates = get_candidates()
eligible, rejected = get_universe()
screened_tickers = set(candidates['Ticker'].astype(str))
all_tickers = sorted(eligible['Ticker'].unique().tolist())
screened_eligible = [t for t in all_tickers if t in screened_tickers]
additional_tickers = [t for t in all_tickers if t not in screened_tickers]
universes = {f'All eligible companies ({len(all_tickers)})': all_tickers,
             f'Screened LBO candidates ({len(screened_eligible)})': screened_eligible,
             f'Additional eligible companies ({len(additional_tickers)})': additional_tickers}
with st.sidebar:
    st.header('Deal configuration')
    source = st.radio('Company data source', ['Existing company database', 'Upload your own company'])
    custom = source == 'Upload your own company'
    uploaded_inputs = None
    if not custom:
        universe = st.selectbox('Company universe', list(universes))
        tickers = universes[universe]
        if not tickers:
            st.info('No eligible companies in this universe.')
            st.stop()
        ticker = st.selectbox('Company', tickers, index=tickers.index('VRSN') if 'VRSN' in tickers else 0, key=f'company_{universe}')
    else:
        ticker = st.text_input('Company name', value='Custom Company', max_chars=100).strip() or 'Custom Company'
        st.caption('Use quarterly standalone financial amounts in USD millions. Positive Delta_NWC is a cash outflow. D&A and CapEx are non-negative.')
        template = create_upload_template()
        st.download_button('Download example CSV', template.to_csv(index=False), 'company_financials.csv', 'text/csv')
        excel = BytesIO()
        template.to_excel(excel, index=False, engine='openpyxl')
        st.download_button('Download example Excel', excel.getvalue(), 'company_financials.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        st.caption('Templates contain fictional example data. Replace all values and dates with your own. Minimum 8 consecutive quarters.')
        uploaded = st.file_uploader('Upload financial data', type=['csv','xlsx'], key='custom_financials')
        confirmed = st.checkbox('I confirm these are quarterly USD millions and I am authorized to upload this data.')
        if uploaded is None or not confirmed:
            st.info('Upload a file and confirm the units to generate analysis.')
            st.stop()
        if uploaded.size > 5 * 1024 * 1024:
            st.error('Please upload a file smaller than 5 MB.')
            st.stop()
        try:
            raw = read_uploaded_file(uploaded)
            uploaded_inputs = prepare_uploaded_inputs(raw, ticker)
        except Exception as exc:
            st.error(f'Unable to validate financial data: {exc}')
            st.stop()
        st.success('Financial inputs validated.')
        with st.expander('Preview aligned financial inputs'):
            st.dataframe(uploaded_inputs['history'], width='stretch')
        st.caption('Analysis updates automatically. Uploaded companies are not added to the database or research results. Avoid uploading confidential data to public deployments.')
    st.divider()
    entry = st.slider('Entry EV / EBITDA', 6.0, 20.0, 10.0, 0.5, format='%gx')
    debt = st.slider('Debt / EBITDA', 0.0, min(8.0, entry-0.5), 3.0, 0.5, format='%gx')
    st.caption('Two-year holding period · 25% tax · 5% mandatory annual amortization (engine defaults).')

ridge_model, lstm_model, engine = get_models()
if custom:
    inputs = uploaded_inputs
    results = {'Ticker': ticker, 'Entry_Revenue': inputs['entry_revenue'].item(),
               'Entry_EBITDA': inputs['entry_ebitda'].item(), 'Interest_Rate': inputs['interest_rate'].item(),
               'History': inputs['history']}
    forecasts = {'Persistence': predict_persistence(inputs), 'Ridge': predict_ridge(ridge_model, inputs), 'LSTM': predict_lstm(lstm_model, inputs)}
    for name, operating in forecasts.items():
        results[name] = {'Forecast': operating, **calculate_lbo_returns(engine, operating, inputs, entry, debt)}
else:
    results = compare_models(ticker, ridge_model, lstm_model, engine, entry_multiple=entry, debt_multiple=debt)
lstm, ridge, persistence = results['LSTM'], results['Ridge'], results['Persistence']
f = lstm['Forecast']; d = lstm['Diagnostics']; ok = valid(lstm)
history = results['History']
is_screened = not custom and ticker in screened_tickers
company = candidates.loc[candidates['Ticker'].astype(str)==ticker].iloc[0] if is_screened else additional_metrics(history)
ev = results['Entry_EBITDA'] * entry
initial_debt = results['Entry_EBITDA'] * debt
initial_equity = ev - initial_debt
repaid = d['Initial_Debt']-d['Remaining_Debt'] if ok else None
reduction = repaid/d['Initial_Debt'] if ok and d['Initial_Debt']>0 else None
exit_ev = f['EBITDA'][-1]*f['Exit_Multiple'] if ok else None
with st.sidebar:
    st.divider()
    st.subheader('Financing summary')
    st.write(f'Interest rate: **{pct(results["Interest_Rate"])}**')
    st.write(f'LSTM exit multiple: **{leverage(f["Exit_Multiple"])}**')
    st.write(f'Ridge exit multiple: **{leverage(ridge["Forecast"]["Exit_Multiple"])}**')
    st.progress(float(debt/entry), text=f'Debt {compact(100*debt/entry, 2)}% · Equity {compact(100*(1-debt/entry), 2)}%')
    st.caption(f'Financial history ends: {history.index.max():%Y-%m-%d} · Not live data')

st.title('LBO Analytics Dashboard')
st.caption('Experimental leveraged buyout analysis · historical data')
overview, screening, forecast, valuation, returns, scenarios, risk, comparison, research = st.tabs(['Overview','Screening','Forecasts','LBO Model','Returns','Scenarios','Risk','Model Comparison','Research'])

with overview:
    st.subheader(f'Company overview · {ticker}')
    st.caption(f'Financial history ends {history.index.max():%Y-%m-%d}; hypothetical forecasts, not live valuations.')
    fit_result = None
    fit_error = None
    score_label = 'LBO Fit Score'
    score_value = 'N/A'
    if is_screened:
        score_value = f"{compact(company['LBO_Fit_Score'])}/100"
    else:
        try:
            fit_result = calculate_fit_score(history)
            score_label = fit_result['Score_Type']
            score_value = f"{fit_result['LBO_Fit_Score']:.1f}/100"
        except (ValueError, OSError) as error:
            fit_error = str(error)

    cards([('LTM Revenue', money(company['LTM_Revenue_M'])),
           ('LTM EBITDA', money(company['LTM_EBITDA_M'])),
           ('Historical EBITDA Margin', percent_points(company['EBITDA_Margin_Pct'])),
           (score_label, score_value)])
    if is_screened:
        st.caption('Screened LBO candidate · Original screening score retained.')
    elif custom:
        st.caption('Uploaded company · Not included in existing candidate rankings. Margin uses latest four aligned quarters.')
    else:
        st.caption('Additional eligible company · Margin uses latest four aligned quarters.')

    if fit_result is not None:
        st.caption(f"Benchmarked against {fit_result['Reference_Companies']} screened companies using {fit_result['Historical_Quarters']} consecutive historical quarters.")
        if fit_result['Historical_Quarters'] < 20:
            st.caption('Preliminary score: shorter history is not directly comparable with full screening scores.')
        with st.expander('LBO Fit Score breakdown'):
            labels = {'Cash_Conversion_Pct': 'Cash conversion',
                      'Margin_Volatility_Pct': 'Margin stability',
                      'Rev_CAGR_Pct': 'Revenue growth',
                      'EBITDA_Margin_Pct': 'EBITDA margin'}
            weights = {'Cash_Conversion_Pct': 35, 'Margin_Volatility_Pct': 30,
                       'Rev_CAGR_Pct': 20, 'EBITDA_Margin_Pct': 15}
            for metric, maximum in weights.items():
                points = fit_result['Score_Components'][metric]
                st.progress(float(np.clip(points / maximum, 0, 1)),
                            text=f'{labels[metric]}: {points:.2f} / {maximum}')
                st.caption(f"Underlying metric: {fit_result['Metrics'][metric]:.2f}%")
            if fit_result['Meets_Screening_Requirements']:
                st.success('Meets the financial screening requirements; no database rank assigned.')
            else:
                st.caption('Does not meet all full screening requirements:')
                for reason in fit_result['Screening_Reasons']:
                    st.write(f'- {reason}')
            st.caption('Relative financial suitability indicator, not a probability of investment success. Scoring uses mean quarterly margin and sample margin volatility over the consecutive history.')
    elif fit_error:
        st.caption(f'Fit score unavailable: {fit_error}')
    st.subheader('Investment highlights')
    st.caption('Residual LSTM V2 · Two-year projection')
    cards([('Projected IRR',pct(lstm['IRR']) if ok else 'N/A'),('Projected MOIC',multiple(lstm['MOIC']) if ok else 'N/A'),('Debt Reduction',pct(reduction)),('Financial Checks',status(lstm))])
    show_status(lstm)
    st.subheader('Acquisition structure')
    cards([('Entry Enterprise Value',money(ev)),('Initial Debt',money(initial_debt)),('Initial Equity',money(initial_equity))])
    st.progress(float(debt/entry), text=f'Debt {compact(100*debt/entry, 2)}% · Equity {compact(100*(1-debt/entry), 2)}%')
    st.caption(f'{leverage(entry)} entry · {leverage(debt)} debt · {leverage(f["Exit_Multiple"])} LSTM exit')

with screening:
    if custom: st.info('Uploaded company is not ranked. The following screening results refer only to the existing database.')
    st.subheader('Company universe')
    cards([('Total datasets',f'{len(all_tickers)+len(rejected):,}'),('Eligible',len(all_tickers)),('Screened',len(screened_eligible)),('Additional eligible',len(additional_tickers))])
    st.caption(f'{len(rejected):,} datasets did not pass input eligibility checks. Eligibility does not establish acquisition suitability.')
    with st.expander('Explore eligible company universe'):
        universe_table = eligible[['Ticker','Latest_Quarter']].copy()
        universe_table['Category'] = np.where(universe_table['Ticker'].isin(screened_tickers),'Screened LBO candidate','Additional eligible')
        st.dataframe(universe_table,hide_index=True,width='stretch')
        st.download_button('Export eligible universe',universe_table.to_csv(index=False),'eligible_companies.csv','text/csv')
    st.subheader('Screened LBO candidates')
    st.caption(f'{len(screened_tickers)} unique companies · Recalculated historical screening, not an investment recommendation')
    with st.expander('Screening filters', expanded=True):
        query = st.text_input('Filter by ticker', placeholder='e.g. VEEV')
        a,b,c = st.columns(3)
        min_ebitda = a.number_input('Minimum EBITDA ($M)', value=0.0, min_value=0.0, format='%.2f')
        min_score = b.slider('Minimum fit score', 0.0, 100.0, 0.0, 1.0, format='%g')
        min_conversion = c.number_input('Minimum cash conversion (%)', value=float(candidates['Cash_Conversion_Pct'].min()), format='%.2f')
        min_growth = st.number_input('Minimum revenue CAGR (%)', value=float(candidates['Rev_CAGR_Pct'].min()), format='%.2f')
    filtered = candidates.loc[candidates['Ticker'].astype(str).str.contains(query,case=False,regex=False) & candidates['LTM_EBITDA_M'].ge(min_ebitda) & candidates['LBO_Fit_Score'].ge(min_score) & candidates['Cash_Conversion_Pct'].ge(min_conversion) & candidates['Rev_CAGR_Pct'].ge(min_growth)].sort_values('LBO_Fit_Score',ascending=False)
    cards([('Universe',len(candidates)),('Matching',len(filtered)),('Top match',filtered.iloc[0]['Ticker'] if len(filtered) else 'N/A')])
    if len(filtered):
        a,b=st.columns(2)
        a.altair_chart(alt.Chart(filtered.head(10)).mark_bar(color=BLUE).encode(x=alt.X('LBO_Fit_Score:Q',title='Fit score',axis=alt.Axis(format='.1~f')),y=alt.Y('Ticker:N',sort='-x',title=None),tooltip=['Ticker',alt.Tooltip('LBO_Fit_Score:Q',format='.1~f')]).properties(height=280),width='stretch')
        b.altair_chart(alt.Chart(filtered).mark_circle(size=75,color=BLUE).encode(x=alt.X('LTM_Revenue_M:Q',title='Revenue ($M)',axis=alt.Axis(format=',.2~f')),y=alt.Y('LBO_Fit_Score:Q',title='Fit score',axis=alt.Axis(format='.1~f')),tooltip=['Ticker',alt.Tooltip('LTM_Revenue_M:Q',format=',.2f'),alt.Tooltip('LBO_Fit_Score:Q',format='.1~f')]).properties(height=280),width='stretch')
    st.dataframe(filtered,hide_index=True,width='stretch',column_config={c: st.column_config.NumberColumn(format='%g' if c in ['LBO_Fit_Score','EBITDA_Margin_Pct','Cash_Conversion_Pct','Rev_CAGR_Pct'] else '%.2f') for c in filtered.select_dtypes(include='number').columns if c != 'Quarters'})
    st.download_button('Export screened candidates',filtered.to_csv(index=False), 'screened_candidates.csv','text/csv')

with forecast:
    st.subheader('Historical financial performance')
    cards([('Cash Conversion',percent_points(company['Cash_Conversion_Pct'])),('Revenue CAGR',percent_points(company['Rev_CAGR_Pct'])),('Margin Volatility',percent_points(company['Margin_Volatility_Pct'],2)),('Historical Quarters',str(len(history)))])
    if not is_screened: st.caption('Cash conversion is the LTM (EBITDA minus CapEx) / EBITDA proxy. CAGR uses first and last four-quarter revenue totals with consecutive quarters; margin volatility is population standard deviation of positive-revenue quarterly EBITDA margins.')
    st.caption(f'{history.index.min():%b %Y} – {history.index.max():%b %Y} · Quarterly financials, USD millions')
    hist = history[['Revenue','EBITDA']].copy().sort_index().rename_axis('Date').reset_index()
    lines(hist,'Date',temporal=True)
    st.subheader('LSTM operating forecast')
    if d is None: st.warning('Raw forecasts failed plausibility checks; shown for research diagnostics only.')
    elif not ok: st.warning('Operating forecasts shown for research; acquisition valuation withheld.')
    last = history.index.max(); y1 = last+pd.DateOffset(years=1); y2=last+pd.DateOffset(years=2)
    st.caption(f'Year 1: {last+pd.Timedelta(days=1):%b %Y} – {y1:%b %Y} | Year 2: {y1+pd.Timedelta(days=1):%b %Y} – {y2:%b %Y}')
    table = pd.DataFrame({label:f[key] for label,key in [('Revenue','Revenue'),('EBITDA','EBITDA'),('CapEx','CapEx'),('Change in NWC','Delta_NWC'),('D&A','DA')]},index=['Year 1','Year 2']).T
    st.dataframe(table,width='stretch',column_config={c: st.column_config.NumberColumn(format='%.2f') for c in table.columns})
    st.download_button('Export operating forecast',table.to_csv(),f'{ticker}_forecast.csv','text/csv')
    periods=['Historical LTM','Year 1','Year 2']
    lines(pd.DataFrame({'Period':periods,'Revenue':[company['LTM_Revenue_M'],*f['Revenue']],'EBITDA':[company['LTM_EBITDA_M'],*f['EBITDA']]}),'Period',periods)
    margins=[f['EBITDA'][i]/f['Revenue'][i] if f['Revenue'][i]>0 else None for i in range(2)]
    cards([(f'Year {i+1} EBITDA Margin',pct(m)) for i,m in enumerate(margins)])
    for i,m in enumerate(margins):
        if m is not None and m>1: st.warning(f'Year {i+1}: EBITDA margin exceeds 100%.')

with valuation:
    st.subheader('LSTM valuation and debt schedule summary')
    show_status(lstm)
    cards([('Exit Enterprise Value',money(exit_ev)),('Exit Equity Value',money(d['Exit_Equity'] if ok else None)),('Equity Profit / Loss',money(d['Exit_Equity']-initial_equity if ok else None))])
    cards([('Remaining Debt',money(d['Remaining_Debt'] if ok else None)),('Accumulated Cash',money(d['Accumulated_Cash'] if ok else None)),('Debt Repaid',money(repaid))])
    if ok:
        st.caption(f'Year 2 EBITDA {money(f["EBITDA"][-1])} × {leverage(f["Exit_Multiple"])} exit multiple')
        if reduction is not None: st.progress(float(np.clip(reduction,0,1)),text=f'{pct(reduction)} of initial debt repaid')
        else: st.caption('No initial debt to repay.')
        st.subheader('Equity investment growth')
        bars(pd.DataFrame({'Stage':['Initial equity','Exit equity'],'Value':[initial_equity,d['Exit_Equity']]}),'Stage','Value',order=['Initial equity','Exit equity'])
    st.subheader('Financial feasibility')
    if d is None: st.info('Not evaluated because the forecast failed plausibility checks.')
    else:
        cards([('Operating Cash Shortfall',money(d['Operating_Shortfall'])),('Missed Mandatory Repayments',money(d['Mandatory_Shortfall']))])
        if d['Financial_Distress']: st.error('Projected cash flows cannot support the selected deal structure.')
        else: st.caption('No funding shortfalls detected; other valuation checks may still fail.')

    st.subheader('Annual LBO financial statement')
    annual = lstm.get('Annual_Schedule')
    if not annual:
        st.info('Annual statement unavailable: forecast rejected.')
    else:
        if not ok:
            st.warning('Conditional projections only. Valuation checks failed; subsequent balances do not establish a funded deal.')
        schedule = pd.DataFrame(annual).set_index('Year')
        fields = {'Revenue':'Revenue','EBITDA':'EBITDA','DA':'D&A','EBIT':'EBIT','Interest_Expense':'Interest expense','EBT':'Earnings before tax','Taxes':'Taxes','Net_Income':'Net income','CapEx':'Capital expenditure','Delta_NWC':'Change in NWC','Free_Cash_Flow':'Free cash flow','Beginning_Debt':'Beginning debt','Mandatory_Required':'Mandatory principal due','Mandatory_Paid':'Mandatory principal paid','Optional_Repayment':'Optional repayment','Ending_Debt':'Ending debt','Beginning_Cash':'Beginning cash','Ending_Cash':'Ending cash','Operating_Shortfall':'Operating shortfall','Mandatory_Shortfall':'Missed principal'}
        statement = schedule[list(fields)].rename(columns=fields).T
        st.caption('USD millions. Expenses and repayments shown as positive deductions; negative NWC change releases cash.')
        display_statement = statement.reset_index().rename(columns={'index':'Financial metric'})
        subtotal_names = {'EBITDA','EBIT','Net income','Free cash flow','Ending debt','Ending cash'}
        styled = display_statement.style.apply(lambda row: ['font-weight: bold; background-color: #1D3047' if row.iloc[0] in subtotal_names else '' for _ in row], axis=1).format({c:'{:,.2f}' for c in statement.columns},na_rep='N/A')
        st.dataframe(styled,hide_index=True,width='stretch',column_config={'Financial metric':st.column_config.TextColumn(width='large')},height=min(800,35*(len(statement)+1)))
        st.download_button('Export annual financial statement',statement.to_csv(),f'{ticker}_annual_lbo.csv','text/csv')
        a,b=st.columns(2)
        with a:
            st.markdown('**Debt deleveraging**')
            debt_path=pd.DataFrame({'Period':['Entry']+schedule.index.tolist(),'Debt':[schedule.iloc[0]['Beginning_Debt'],*schedule['Ending_Debt']]})
            st.altair_chart(alt.Chart(debt_path).mark_line(point=True,color=BLUE).encode(x=alt.X('Period:N',sort=debt_path['Period'].tolist()),y=alt.Y('Debt:Q',title='Debt ($M)',axis=alt.Axis(format=',.2~f')),tooltip=['Period',alt.Tooltip('Debt:Q',format=',.2f')]).properties(height=250),width='stretch')
        with b:
            st.markdown('**Annual free cash flow**')
            flow=schedule.reset_index()
            st.altair_chart(alt.Chart(flow).mark_bar().encode(x=alt.X('Year:N',sort=None,axis=alt.Axis(labelAngle=0),title=None),y=alt.Y('Free_Cash_Flow:Q',title='Cash flow ($M)',axis=alt.Axis(format=',.2~f')),color=alt.condition('datum.Free_Cash_Flow < 0',alt.value('#EF4444'),alt.value(BLUE)),tooltip=['Year',alt.Tooltip('Free_Cash_Flow:Q',format=',.2f')]).properties(height=250),width='stretch')

# All hypothetical cases use the same validated engine and predictor checks.
def evaluate(entry_m, exit_m, debt_m, ebitda_shock=0.0, rate_shock=0.0):
    scenario = dict(f)
    scenario['EBITDA'] = np.asarray(f['EBITDA'], dtype=float) * (1+ebitda_shock)
    scenario['Exit_Multiple'] = float(exit_m)
    inputs = {'entry_ebitda':torch.tensor([results['Entry_EBITDA']],dtype=torch.float32),
              'interest_rate':torch.tensor([max(0.,results['Interest_Rate']+rate_shock)],dtype=torch.float32)}
    if not 0 <= debt_m < entry_m or exit_m <= 0:
        return {'IRR':None,'MOIC':None,'Warnings':['Invalid financing assumptions'],'Diagnostics':None,'Annual_Schedule':None}
    return calculate_lbo_returns(engine,scenario,inputs,entry_m,debt_m)

with returns:
    st.subheader('Equity value creation waterfall')
    if ok:
        start=float(initial_equity)
        final_ebitda=float(f['EBITDA'][-1])
        effects=[('EBITDA change',(final_ebitda-results['Entry_EBITDA'])*entry),('Multiple change',final_ebitda*(float(f['Exit_Multiple'])-entry)),('Debt repayment',float(repaid)),('Retained cash',float(d['Accumulated_Cash']))]
        raw_exit=start+sum(v for _,v in effects)
        floor=max(0.,-raw_exit)
        if floor>0: effects.append(('Equity floor',floor))
        residual=float(d['Exit_Equity'])-(start+sum(v for _,v in effects))
        if abs(residual)>0.01: effects.append(('Reconciliation',residual))
        bridge=[{'Stage':'Entry equity','Start':0.,'End':start,'Change':start,'Type':'Total'}]
        running=start
        for label,change in effects:
            bridge.append({'Stage':label,'Start':running,'End':running+change,'Change':change,'Type':'Increase' if change>=0 else 'Decrease'})
            running+=change
        bridge.append({'Stage':'Exit equity','Start':0.,'End':float(d['Exit_Equity']),'Change':float(d['Exit_Equity']),'Type':'Total'})
        wf=pd.DataFrame(bridge)
        wf['Top'] = wf[['Start','End']].max(axis=1)
        wf['Label'] = [f'{v:,.2f}' if t=='Total' else f'{v:+,.2f}' for v,t in zip(wf.Change,wf.Type)]
        wf['Next'] = wf.Stage.shift(-1)
        stage_axis = alt.X('Stage:N',sort=wf.Stage.tolist(),axis=alt.Axis(labelAngle=0,labelLimit=150),title=None)
        base = alt.Chart(wf).encode(x=stage_axis)
        bars_wf = base.mark_bar(size=42).encode(y=alt.Y('Start:Q',title='Equity value ($M)',axis=alt.Axis(format=',.2~f')),y2='End:Q',color=alt.Color('Type:N',scale=alt.Scale(domain=['Total','Increase','Decrease'],range=[BLUE,GREEN,'#EF4444']),title=None),tooltip=['Stage',alt.Tooltip('Change:Q',format=',.2f'),alt.Tooltip('End:Q',format=',.2f')])
        connectors = base.transform_filter('isValid(datum.Next)').mark_rule(color=SLATE,strokeDash=[4,3],opacity=.65).encode(x2='Next:N',y='End:Q')
        labels = base.mark_text(dy=-10,color='#F1F5F9',fontSize=11).encode(y='Top:Q',text='Label:N')
        st.altair_chart((connectors+bars_wf+labels).properties(height=320),width='stretch')
        cards([('Entry equity',money(start)),('Exit equity',money(d['Exit_Equity'])),('Equity profit / loss',money(d['Exit_Equity']-start))])
        st.caption('EBITDA effect uses entry multiple; multiple effect uses exit EBITDA. Debt repayment and retained cash reconcile enterprise value to equity.')
        with st.expander('Waterfall calculations'):
            st.dataframe(wf.style.format({'Start':'{:,.2f}','End':'{:,.2f}','Change':'{:,.2f}'}),hide_index=True,width='stretch')
    else:
        st.info('Waterfall withheld because valuation checks failed.')

    st.subheader('Investment return targets')
    target=st.number_input('Target annual IRR (%)',0.,100.,20.,1.,format='%.2f')/100
    if ok and f['EBITDA'][-1]>0:
        net_debt=d['Remaining_Debt']-d['Accumulated_Cash']
        final=float(f['EBITDA'][-1])
        required=initial_equity*(1+target)**2
        cards([('Break-even exit multiple',multiple(max(0,(initial_equity+net_debt)/final))),('Target exit multiple',multiple(max(0,(required+net_debt)/final))),('Required exit equity',money(required))])
        cards([('Maximum entry EV at target',money(initial_debt+d['Exit_Equity']/(1+target)**2)),('IRR vs target',f"{(lstm['IRR']-target)*100:+.2f} pp")])
        st.caption('Target calculations hold debt, operating forecasts and exit financing balances fixed.')
    else: st.info('Return targets unavailable for rejected or unfunded forecasts.')
    st.subheader('Entry / exit multiple sensitivity')
    st.caption('Initial debt multiple held fixed; each cell is recalculated by the shared engine. N/A means checks failed.')
    rows=[]
    for em in [entry+i*.5 for i in range(-2,3)]:
        for xm in [float(f['Exit_Multiple'])+i*.5 for i in range(-2,3)]:
            r=evaluate(em,xm,debt)
            rows.append({'Entry':em,'Exit':xm,'IRR':r['IRR']*100 if valid(r) else None,'Label':pct(r['IRR']) if valid(r) else 'N/A'})
    sensitivity=pd.DataFrame(rows)
    base=alt.Chart(sensitivity).encode(x=alt.X('Exit:O',title='Exit multiple',axis=alt.Axis(labelAngle=0,format='.2~f')),y=alt.Y('Entry:O',title='Entry multiple',axis=alt.Axis(format='.2~f')))
    heat=base.mark_rect().encode(color=alt.condition('isValid(datum.IRR)',alt.Color('IRR:Q',scale=alt.Scale(scheme='redyellowgreen',domainMid=0),title='IRR (%)',legend=alt.Legend(format='.2f')),alt.value('#334155')),tooltip=[alt.Tooltip('Entry:Q',format='.2~f'),alt.Tooltip('Exit:Q',format='.2~f'),'Label'])
    st.altair_chart((heat+base.mark_text(color='white',fontWeight='bold').encode(text='Label:N')).properties(height=280),width='stretch')
    st.download_button('Export sensitivity',sensitivity.to_csv(index=False),f'{ticker}_sensitivity.csv','text/csv')

with scenarios:
    st.subheader('Bull / base / bear stress tests')
    st.caption('Illustrative shocks to both years of EBITDA; revenue, CapEx, D&A and working capital held fixed. No probabilities assigned.')
    a,b=st.columns(2)
    with a:
        st.markdown('**Bear case**')
        be=st.slider('EBITDA change (%)',-60.,0.,-20.,1.,format='%.2f',key='bear_e')
        br=st.slider('Rate increase (pp)',0.,10.,2.,.5,format='%.2f',key='bear_r')
        bm=st.slider('Exit multiple reduction',0.,5.,1.,.5,format='%g',key='bear_m')
    with b:
        st.markdown('**Bull case**')
        ue=st.slider('EBITDA change (%)',0.,60.,20.,1.,format='%.2f',key='bull_e')
        ur=st.slider('Rate reduction (pp)',0.,10.,1.,.5,format='%.2f',key='bull_r')
        um=st.slider('Exit multiple increase',0.,5.,1.,.5,format='%g',key='bull_m')
    rows=[]
    for name,e,r,m in [('Bear',be,br,-bm),('Base',0,0,0),('Bull',ue,-ur,um)]:
        xm=float(f['Exit_Multiple'])+m
        result=evaluate(entry,xm,debt,e/100,r/100)
        diag=result['Diagnostics'] or {}
        rows.append({'Scenario':name,'EBITDA shock (%)':e,'Interest rate (%)':max(0,results['Interest_Rate']+r/100)*100,'Exit multiple':xm,'IRR (%)':result['IRR']*100 if valid(result) else None,'MOIC':result['MOIC'] if valid(result) else None,'Operating shortfall ($M)':diag.get('Operating_Shortfall'),'Mandatory shortfall ($M)':diag.get('Mandatory_Shortfall'),'Status':status(result),'Warnings':'; '.join(result['Warnings'])})
    frame=pd.DataFrame(rows)
    cards([(row['Scenario']+' IRR',pct(row['IRR (%)']/100) if pd.notna(row['IRR (%)']) else 'N/A') for row in rows])
    st.dataframe(frame,hide_index=True,width='stretch',column_config={c: st.column_config.NumberColumn(format='%g' if c in ['EBITDA shock (%)','Exit multiple'] else '%.2f') for c in ['EBITDA shock (%)','Interest rate (%)','Exit multiple','IRR (%)','MOIC','Operating shortfall ($M)','Mandatory shortfall ($M)']})
    st.altair_chart(alt.Chart(frame.dropna(subset=['IRR (%)'])).mark_bar().encode(x=alt.X('Scenario:N',sort=['Bear','Base','Bull']),y=alt.Y('IRR (%):Q',axis=alt.Axis(format='.2~f')),color=alt.Color('Scenario:N',scale=alt.Scale(domain=['Bear','Base','Bull'],range=['#EF4444',BLUE,GREEN]),legend=None),tooltip=['Scenario',alt.Tooltip('IRR (%):Q',format='.2f')]).properties(height=250),width='stretch')
    st.download_button('Export scenarios',frame.to_csv(index=False),f'{ticker}_scenarios.csv','text/csv')

    st.divider()
    st.subheader('Leverage sensitivity')
    st.caption('All three models use the same entry multiple and interest rate; each retains its own exit multiple and operating forecasts. N/A denotes withheld returns.')
    lev_rows=[]
    inputs={'entry_ebitda':torch.tensor([results['Entry_EBITDA']],dtype=torch.float32),'interest_rate':torch.tensor([results['Interest_Rate']],dtype=torch.float32)}
    for lev in np.arange(0,min(8.,entry-.5)+.01,.5):
        for name,model_result in [('LSTM',lstm),('Ridge',ridge),('Persistence',persistence)]:
            rr=calculate_lbo_returns(engine,model_result['Forecast'],inputs,entry,float(lev))
            dd=rr['Diagnostics'] or {}
            lev_rows.append({'Debt multiple':float(lev),'Model':name,'IRR (%)':rr['IRR']*100 if valid(rr) else None,'MOIC':rr['MOIC'] if valid(rr) else None,'Operating shortfall ($M)':dd.get('Operating_Shortfall'),'Missed principal ($M)':dd.get('Mandatory_Shortfall'),'Status':status(rr)})
    lev_df=pd.DataFrame(lev_rows)
    highest=[]
    for name in ['LSTM','Ridge','Persistence']:
        passed=lev_df[(lev_df.Model==name)&(lev_df.Status=='Passed')]
        highest.append((name+' highest tested feasible leverage',leverage(passed['Debt multiple'].max()) if not passed.empty else 'N/A'))
    cards(highest)
    st.caption('Highest passing point on the tested 0.5x grid, not a borrowing recommendation or exact debt capacity.')
    for metric,col in zip(['IRR (%)','MOIC'],st.columns(2)):
        with col:
            chart_data = lev_df.copy()
            chart_data[metric] = pd.to_numeric(chart_data[metric],errors='coerce')
            chart_data['Segment'] = chart_data.groupby('Model')[metric].transform(lambda v: v.isna().cumsum())
            base = alt.Chart(chart_data).encode(x=alt.X('Debt multiple:Q',axis=alt.Axis(format='.1~f')),y=alt.Y(metric+':Q',axis=alt.Axis(format='.2~f')),color=alt.Color('Model:N',scale=alt.Scale(domain=['Ridge','LSTM','Persistence'],range=[SLATE,BLUE,GREEN])),tooltip=['Model',alt.Tooltip('Debt multiple:Q',format='.1~f'),alt.Tooltip(metric+':Q',format='.2f'),'Status'])
            curve = base.mark_line(point=True).encode(detail='Segment:N',order='Debt multiple:Q')
            selected = alt.Chart(pd.DataFrame({'Selected':[debt]})).mark_rule(color='#F59E0B',strokeDash=[5,4]).encode(x='Selected:Q',tooltip=[alt.Tooltip('Selected:Q',title='Selected leverage',format='.1~f')])
            st.altair_chart((curve+selected).properties(height=260),width='stretch')
    st.caption('Dashed amber line: selected debt multiple. Lines stop at failed scenarios.')
    st.dataframe(lev_df.assign(**{c:lev_df[c].map(lambda v: 'N/A' if pd.isna(v) else f'{v:,.2f}') for c in ['IRR (%)','MOIC','Operating shortfall ($M)','Missed principal ($M)']}),hide_index=True,width='stretch')
    st.download_button('Export leverage sensitivity',lev_df.to_csv(index=False),f'{ticker}_leverage.csv','text/csv')

with risk:
    st.subheader('Transaction risk indicators')
    st.caption('Diagnostic indicators, not a credit rating or probability of default.')
    cards([('Entry leverage',leverage(debt)),('Forecast / funding checks',status(lstm)),('Exit leverage',multiple(d['Remaining_Debt']/f['EBITDA'][-1]) if ok and f['EBITDA'][-1]>0 else 'N/A')])
    show_status(lstm)
    if d is not None:
        cards([('Operating shortfall',money(d['Operating_Shortfall'])),('Missed principal',money(d['Mandatory_Shortfall']))])
    st.subheader('Annual credit analysis')
    if not lstm.get('Annual_Schedule'):
        st.info('Credit ratios unavailable because forecast checks failed.')
    else:
        credit=pd.DataFrame(lstm['Annual_Schedule']).set_index('Year').apply(pd.to_numeric,errors='coerce')
        if not ok: st.warning('Conditional credit projections for an unfunded or otherwise invalid deal; not a credit rating.')
        cards([('Minimum DSCR',multiple(credit['DSCR'].min())),('Minimum interest coverage',multiple(credit['Interest_Coverage'].min())),('Final modeled leverage',multiple(credit['Ending_Leverage'].iloc[-1]))])
        credit_fields={'CFADS':'Cash available for debt service ($M)','Scheduled_Debt_Service':'Scheduled debt service ($M)','DSCR':'DSCR (x)','Interest_Coverage':'Interest coverage (x)','Ending_Leverage':'Ending leverage (x)','Operating_Shortfall':'Operating shortfall ($M)','Mandatory_Shortfall':'Missed principal ($M)'}
        st.dataframe(credit[list(credit_fields)].rename(columns=credit_fields).T.style.format('{:,.2f}',na_rep='N/A'),width='stretch')
        for metric,col in zip(['DSCR','Interest_Coverage'],st.columns(2)):
            with col:
                st.markdown('**'+('Debt service coverage' if metric=='DSCR' else 'Interest coverage')+'**')
                credit_plot=credit.reset_index()
                if credit_plot[metric].notna().any():
                    base=alt.Chart(credit_plot).encode(x=alt.X('Year:N',sort=None,axis=alt.Axis(labelAngle=0),title=None),y=alt.Y(metric+':Q',title='Coverage (x)',axis=alt.Axis(format='.2~f')))
                    chart=base.mark_bar(color=BLUE).encode(tooltip=['Year',alt.Tooltip(metric+':Q',format='.2f')])
                    reference=alt.Chart(pd.DataFrame({'Reference':[1.0]})).mark_rule(color='#F59E0B',strokeDash=[5,4]).encode(y='Reference:Q')
                    st.altair_chart((chart+reference).properties(height=220),width='stretch')
                else:
                    st.info('Coverage ratio unavailable (zero or undefined denominator).')
        st.caption('Dashed line: 1x coverage reference, not a lender covenant.')
        if credit['DSCR'].lt(1).any(): st.warning('At least one year has DSCR below 1x; current operating cash flow does not cover scheduled debt service.')
        st.caption('DSCR = (free cash flow + interest) / (interest + required principal). Interest coverage = EBIT / interest. Ending leverage = ending debt / EBITDA. Undefined ratios are N/A; these are not lender covenant tests.')


with comparison:
    st.subheader('Residual LSTM vs. Ridge and Persistence')
    rows=[]
    for name,r in [('LSTM',lstm),('Ridge',ridge),('Persistence',persistence)]:
        rows.append({'Model':name,'IRR':pct(r['IRR']) if valid(r) else 'N/A','MOIC':multiple(r['MOIC']) if valid(r) else 'N/A','Status':status(r)})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    for name,r in [('LSTM',lstm),('Ridge',ridge),('Persistence',persistence)]:
        for warning in r['Warnings']: st.caption(f'{name}: {warning}')
    st.caption('Raw operating forecasts are shown even when valuation is withheld.')
    for metric,col in zip(['Revenue','EBITDA'],st.columns(2)):
        with col:
            st.subheader(f'{metric} forecast')
            data=pd.DataFrame({'Year':['Year 1','Year 2'],'Ridge':ridge['Forecast'][metric],'LSTM':f[metric],'Persistence':persistence['Forecast'][metric]}).melt(id_vars='Year',var_name='Model',value_name='Value')
            bars(data,'Year','Value','Model',['Year 1','Year 2'])

    st.divider()
    st.subheader('Complete operating forecast comparison')
    comparison_rows=[]
    for label,key in [('Revenue','Revenue'),('EBITDA','EBITDA'),('CapEx','CapEx'),('Change in NWC','Delta_NWC'),('NWC ratio (%)','NWC_Ratio'),('D&A','DA')]:
        for i in range(len(f['Revenue'])):
            scale=100 if key=='NWC_Ratio' else 1
            lv=float(f[key][i])*scale; rv=float(ridge['Forecast'][key][i])*scale
            comparison_rows.append({'Metric':label,'Year':f'Year {i+1}','LSTM':lv,'Ridge':rv,'Persistence':float(persistence['Forecast'][key][i])*scale,'LSTM - Ridge':lv-rv,'Difference (%)':(lv-rv)/abs(rv)*100 if rv!=0 and key!='NWC_Ratio' else None})
    full=pd.DataFrame(comparison_rows)
    st.dataframe(full.assign(**{c:full[c].map(lambda v: 'N/A' if pd.isna(v) or not np.isfinite(v) else f'{v:,.2f}') for c in ['LSTM','Ridge','Persistence','LSTM - Ridge','Difference (%)']}),hide_index=True,width='stretch')
    st.caption('USD millions except NWC ratio, whose absolute difference is in percentage points. Relative differences use absolute Ridge values; undefined differences are N/A. Differences are not forecast errors.')
    metric_choice=st.selectbox('Compare forecast variable',full.Metric.unique(),key='compare_all_metrics')
    plot=full[full.Metric==metric_choice].melt(id_vars='Year',value_vars=['LSTM','Ridge','Persistence'],var_name='Model',value_name='Value')
    st.altair_chart(alt.Chart(plot).mark_bar().encode(x=alt.X('Year:N',sort=None,axis=alt.Axis(labelAngle=0),title=None),xOffset='Model:N',y=alt.Y('Value:Q',title='Percent' if metric_choice=='NWC ratio (%)' else 'USD millions',axis=alt.Axis(format=',.2~f')),color=alt.Color('Model:N',scale=alt.Scale(domain=['Ridge','LSTM','Persistence'],range=[SLATE,BLUE,GREEN])),tooltip=['Year','Model',alt.Tooltip('Value:Q',format=',.2f')]).properties(height=260),width='stretch')
    st.download_button('Export complete model comparison',full.to_csv(index=False),f'{ticker}_model_comparison.csv','text/csv')

with research:
    st.subheader('Independent company-level forecasting evaluation')
    st.caption('272 test samples from 65 unseen companies; zero company overlap. Two annual forecasts per sample. Not a time-held-out test.')
    research_dir = ROOT / 'Data/processed/experiment'
    metrics = pd.read_csv(research_dir / 'final_test_metrics.csv')
    metric = st.selectbox('Forecast error metric', ['MAE','RMSE','R2'], key='research_metric')
    table = metrics.pivot(index='Variable', columns='Model', values=metric)
    st.dataframe(table.style.format('{:,.4f}'), width='stretch')
    st.altair_chart(alt.Chart(metrics).mark_bar().encode(x=alt.X('Variable:N',title=None),xOffset='Model:N',y=alt.Y(metric+':Q',title=metric),color='Model:N',tooltip=['Variable','Model',metric]).properties(height=280),width='stretch')
    st.caption('MAE and RMSE are in USD millions; R2 is unitless. LSTM beats Ridge on 12 of 15 metrics, but Persistence wins on CapEx and D&A.')
    st.subheader('Standardized test loss')
    loss = pd.read_csv(research_dir / 'final_test_loss.csv')
    st.dataframe(loss,hide_index=True,width='stretch')
    st.caption('Lower is better. Persistence has the lowest standardized test loss; LSTM is not universally superior.')
    st.subheader('Hypothetical LBO return evaluation')
    st.caption('Fixed 10x entry, 3x debt, 10x exit. Reference returns use realized financial inputs, not actual acquisition returns. Independent of sidebar settings.')
    errors = pd.read_csv(research_dir / 'final_lbo_errors.csv')
    st.dataframe(errors,hide_index=True,width='stretch')
    st.caption('LSTM has lower return errors on the 99 common valid scenarios. Ridge has lower errors on its own pairwise-valid subset; those subsets differ.')
    st.dataframe(pd.read_csv(research_dir / 'final_lbo_coverage.csv'),hide_index=True,width='stretch')
    st.subheader('Financial distress classification')
    st.dataframe(pd.read_csv(research_dir / 'final_lbo_distress.csv'),hide_index=True,width='stretch')
    st.caption('Rejected cases are excluded from classification metrics. LSTM has lower distress recall than both benchmarks.')
    st.subheader('Expanded universe valuation coverage')
    coverage = pd.read_csv(research_dir / 'universe_valuation_coverage.csv')
    st.dataframe(coverage,hide_index=True,width='stretch')
    st.altair_chart(alt.Chart(coverage).mark_bar().encode(x=alt.X('Universe:N',axis=alt.Axis(labelAngle=0),title=None),xOffset='Model:N',y=alt.Y('Coverage_Pct:Q',title='Coverage (%)',scale=alt.Scale(domain=[0,100])),color='Model:N',tooltip=['Universe','Model','Valid','Companies','Coverage_Pct']).properties(height=280),width='stretch')
    st.caption('Coverage measures acceptance by financial checks, not accuracy. The expanded universe includes training and validation companies.')
    with st.expander('Methodology and research limitations'):
        st.markdown("""- 1,174 training samples, 236 validation samples and 272 independent company-held-out test samples.
- Both residual models use eight quarters of five financial and four macroeconomic features, with annual revenue scaling. Persistence repeats the latest annual financials.
- Ridge alpha 500 (SVD); residual LSTM V2 has 57,354 trainable parameters.
- Training input histories end in December 2023. Later macroeconomic inputs can cause extrapolation failures, particularly for Ridge. No macroeconomic inputs are replaced or clipped.
- Historical financial data are not live market data. Listing status and industry suitability are not verified.
- Financial distress refers to the hypothetical acquisition, not the actual company. Financing, taxation and exit assumptions are simplified.
- Forecasts and hypothetical returns do not guarantee future performance.""")

st.caption('All financial amounts in USD millions unless otherwise stated.')
