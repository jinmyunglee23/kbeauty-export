"""실행 명령은 python -m streamlit run app.py 입니다."""
import hashlib
import hmac
import csv
from io import StringIO
import streamlit as st
import numpy as np
import pandas as pd
import altair as alt
import forecast as f

st.set_page_config(page_title="K-뷰티 수출시장 탐색", layout="wide")
st.html("""<style>
.stMainBlockContainer {max-width:1130px;padding-top:3.3rem;padding-bottom:3rem;}
h1,h2,h3,[data-testid="stMetricValue"]{font-weight:500!important;letter-spacing:-.035em}
.tag {color:#A03650;letter-spacing:0.08em;font-size:.83rem;margin-bottom:.5rem}
[data-testid="stMetric"] {padding:1rem;background:#fff6f6;border-radius:14px;color:#371b2b}
[data-testid="stMetricLabel"] p {color:#723d50}
</style>""")
st.html('<div class="tag">K–BEAUTY　 /　 TRADE OUTLOOK　　 2027 Q1</div>')
if not st.session_state.get("ok"):
    st.title("다음 분기, 어느 시장을 먼저 볼까요?")
    st.write("한국 기초·미용 화장품류의 18개 수출시장을 비교합니다.")
    with st.form("entry", clear_on_submit=True):
        pw = st.text_input("접속 비밀번호", type="password")
        if st.form_submit_button("시장 분석 열기", type="primary"):
            if hmac.compare_digest(hashlib.sha256(pw.encode()).hexdigest(),
                                   "3d9923eb6d93ee4103931b99d2c734a76b9aaed2731512a2401175d2dfc204f2"):
                st.session_state.ok = True
                st.rerun()
            else:
                st.error("비밀번호를 다시 확인하세요.")
    st.stop()


def download(table, title, name):
    st.download_button(title, table.to_csv(index=False).encode("utf-8-sig"), name, "text/csv")


def prepare(file):
    """공개 예시와 같은 구조의 CSV를 검증해 시장 이름과 금액을 반환한다."""
    if file is None:
        return f.markets, f.sales
    if file.size > 2_000_000:
        raise ValueError("2MB 이하의 월별 CSV를 선택하세요.")
    table = list(csv.reader(StringIO(file.getvalue().decode("utf-8-sig"))))
    if len(table) < 2 or not table[0] or table[0][0].strip() != "month":
        raise ValueError("첫 열 이름이 month인 예시 양식을 사용하세요.")
    names = [v.strip() for v in table[0][1:]]
    if not 2 <= len(names) <= 50 or len(set(names)) != len(names):
        raise ValueError("중복되지 않는 시장 이름이 2~50개 필요합니다.")
    if any(not s or len(s)>35 or s[0] in '=+-@' for s in names):
        raise ValueError("시장 이름을 확인하세요. 35자 이내의 짧은 이름이 필요합니다.")
    if any(len(row)!=len(names)+1 for row in table[1:]):
        raise ValueError("열 개수가 다른 행이 있습니다. 예시 파일을 확인하세요.")
    dates = [r[0].strip() for r in table[1:]]
    if len(set(dates)) != len(dates):
        raise ValueError("같은 월이 중복됩니다. 월별로 한 행만 남겨 주세요.")
    if sorted(dates) != f.months:
        raise ValueError("2020-01부터 2026-11까지 83개월을 빠짐없이 입력하세요.")
    frame = pd.DataFrame([r[1:] for r in table[1:]], index=dates, columns=names).sort_index()
    clean = frame.apply(lambda s: pd.to_numeric(s.str.replace(r"[$,\s]", "", regex=True), errors="coerce"))
    if not np.isfinite(clean.to_numpy()).all() or (clean<=0).any().any():
        raise ValueError("공란·문자·0 이하 금액은 예측에 사용할 수 없습니다. 원자료를 확인하세요.")
    if (clean>1e12).any().any() or (clean<1).any().any():
        raise ValueError("달러 단위와 입력 범위(1~1조 달러)를 확인하세요.")
    return names, clean.to_numpy(dtype=float)


@st.cache_data(show_spinner="시점별 예측과 실제 수출액을 비교합니다.")
def analyse(sales, markets, version):
    actual, preds = f.evaluate(sales)
    model = f.choose(actual, preds)
    estimate = f.predict(f.NOW, model, sales)
    base = f.predict(f.NOW, f.SAME, sales)
    frame = pd.DataFrame({
        "시장": markets, "예측액": estimate / 1e6, "전년 동기": base / 1e6,
        "증가액": (estimate-base)/1e6, "증가율": (estimate/base-1)*100,
        "과거 오차율": f.wape(actual[4:], preds[model][4:], axis=0)})
    return frame, actual, preds, model


st.title("K-뷰티 수출시장 탐색")
with st.expander("데이터 불러오기 · 기본 자료 또는 CSV"):
    st.write("기본 예시에는 한국의 기초·미용 화장품류 수출액이 들어 있습니다. 다른 자료를 시험하려면 같은 양식으로 올려 주세요.")
    st.download_button("예시 CSV 받기", (f.ROOT/"exports.csv").read_bytes(), "exports.csv", "text/csv")
    st.caption("첫 열 month, 이후 열은 시장별 월 수출액(미 달러)입니다. 2020-01~2026-11의 83개월과 2~50개 시장을 입력하세요.")
    file = st.file_uploader("내 수출 자료 적용", type=["csv"])
try:
    markets, sales = prepare(file)
except (ValueError, csv.Error, UnicodeError) as err:
    st.error(f"자료 확인 필요 · {err}")
    st.stop()
df, actual, preds, model = analyse(sales, markets, f.fx.tobytes())
source = "공개 통계 · HS 330499" if file is None else "사용자 CSV"
st.caption(f"2027년 1분기 전망　·　{source}　·　{len(markets)}개 시장　·　2026년 11월 실적까지 반영")
overview, explore, train, check, matrix, detail, steps = st.tabs([
    "시장 비교", "데이터 점검 및 탐색", "모형 실험", "검증 결과", "혼동행렬", "시장별 추이", "분석 8단계"])
with overview:
    st.subheader("해외영업에서 무엇을 우선하시나요?")
    left, right, risk = st.columns([1.5, 1, 1])
    goal = left.radio("우선순위", ["수출 규모", "증가액", "증가율"], horizontal=True)
    threshold = right.number_input("최소 예측액 (백만 달러)", 0, 1000000, 0, step=10)
    maxerr = risk.selectbox("허용할 과거 오차율", [None, 10, 15, 20, 25, 30],
                            format_func=lambda n: "제한 없음" if n is None else f"{n}% 이하")
    sortby = "예측액" if goal == "수출 규모" else goal
    keep = (df["예측액"] >= threshold) & (df["과거 오차율"] <= (maxerr or np.inf))
    show = df[keep].sort_values(sortby, ascending=False).reset_index(drop=True)
    if show.empty:
        st.info("조건을 충족하는 시장이 없습니다. 최소 예측액을 낮추거나 허용 오차율을 높여 보세요.")
    else:
        best = show.iloc[0]
        a,b,c = st.columns(3)
        a.metric(f"{goal} 1위 · {len(show)}개 시장 중", best["시장"])
        b.metric("분기 수출액 예측", f'{best["예측액"]:,.1f}백만 달러')
        c.metric("전년 동기 대비", f'{best["증가율"]:+.1f}%')
        st.write(f'{best["시장"]}의 2026년 1분기 실적은 {best["전년 동기"]:,.1f}백만 달러입니다. '
                 f'이 시장의 과거 7개 분기 예측 오차율은 {best["과거 오차율"]:.1f}%입니다.')
        st.caption("수출액이 작았던 시장은 증가율이 크게 나타날 수 있습니다. 증가액과 과거 오차율도 함께 살펴보세요.")
        unit = "%" if sortby == "증가율" else "백만 달러"
        compare_chart = alt.Chart(show.head(6)).mark_bar(color="#ac4261", cornerRadiusEnd=4).encode(
            x=alt.X(sortby+":Q", title=f"{sortby} ({unit})"), y=alt.Y("시장:N",sort="-x",title=None),
            tooltip=["시장",alt.Tooltip(sortby+":Q",format=",.1f"),alt.Tooltip("과거 오차율:Q",format=".1f")])
        st.altair_chart(compare_chart.properties(height=min(6,len(show))*32), width="stretch")
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={**{c: st.column_config.NumberColumn(c+" (백만 $)",format="%.1f")
                                         for c in ["예측액","전년 동기","증가액"]},
                                    **{c: st.column_config.NumberColumn(c,format="%.1f%%")
                                       for c in ["증가율","과거 오차율"]}})
        named = show.rename(columns={c:c+" (백만 USD)" for c in ["예측액","전년 동기","증가액"]})
        download(named.round(3), "선택한 시장 결과 저장", "Kbeauty_2027Q1.csv")
with detail:
    country = st.selectbox("비교할 시장", markets)
    idx = markets.index(country)
    st.subheader(f"{country} 월별 수출액")
    series = pd.DataFrame({"월":pd.to_datetime(f.months), "수출액":sales[:, idx]/1e6})
    chart = alt.Chart(series).mark_line(color="#ac4261", strokeWidth=2.7).encode(
        x=alt.X("월:T",title=None,axis=alt.Axis(format="%Y")),
        y=alt.Y("수출액:Q",title="백만 달러"),
        tooltip=[alt.Tooltip("월:T",format="%Y-%m"),alt.Tooltip("수출액:Q",format=",.2f",title="백만 달러")])
    st.altair_chart(chart.properties(height=270), width="stretch")
    st.write("최근 7개 분기 실제 수출액과 모형 예측값 (백만 달러)")
    st.dataframe(pd.DataFrame({"분기":[f.quarter(t) for t in f.TEST[4:]],
        "실제":actual[4:,idx]/1e6, "예측":preds[model][4:,idx]/1e6,
        "예측 − 실제":(preds[model][4:,idx]-actual[4:,idx])/1e6}).round(2), hide_index=True, width="stretch")
with explore:
    st.subheader("월별 자료에 누락이나 중복이 있나요?")
    original = pd.DataFrame(sales, index=f.months, columns=markets)
    original.index.name = "월"
    st.caption("월별 중복과 빈칸을 점검하고 달러 표시와 쉼표를 제거한 뒤 월 순서로 정렬했습니다. 실제 급증·급락은 그대로 남겼습니다.")
    a,b,c,d = st.columns(4)
    a.metric("월 × 시장", f"{original.size:,}건")
    b.metric("입력 표", f"83행 {len(markets)+1}열")
    c.metric("결측 금액", f"{original.isna().sum().sum()}건")
    d.metric("중복 월", f"{original.index.duplicated().sum()}건")
    with st.expander("정리한 원자료와 기술통계 보기"):
        st.write("월 수출액 원자료 (달러)")
        st.dataframe(original, width="stretch")
        st.write("시장별 기술통계 (백만 달러)")
        desc = (original/1e6).describe().T
        desc.columns = ["개월","평균","표준편차","최솟값","25%","중앙값","75%","최댓값"]
        st.dataframe(desc.round(2), width="stretch")
    a,b = st.columns([2,1])
    group = a.multiselect("시장 선택",markets,default=[m for m in ("미국","중국","일본") if m in markets] or markets[:2],
                          max_selections=6)
    plot = b.selectbox("그래프", ["월별 추이","분포 상자그림","상관관계"])
    until = st.radio("탐색 시점",["첫 학습 구간 · 2023년 11월까지", "전체 기간"], horizontal=True)
    sample = (original[group].iloc[:47] if until.startswith("첫") else original[group])/1e6
    if not group:
        st.info("그래프에 표시할 시장을 선택하세요.")
    elif plot == "상관관계":
        corr = sample.corr().round(2)
        st.dataframe(corr, width="stretch")
        st.caption("월별 금액의 피어슨 상관계수입니다. 공통 추세 때문에 상관이 높아질 수 있습니다.")
    else:
        long = sample.reset_index().melt("월",var_name="시장",value_name="금액")
        baseplot = alt.Chart(long)
        if plot == "월별 추이":
            eda = baseplot.mark_line().encode(x=alt.X("월:T",title=None), color="시장:N",
                y=alt.Y("금액:Q",title="수출액 (백만 달러)"),tooltip=["월","시장",alt.Tooltip("금액:Q",format=".2f")])
        else:
            eda = baseplot.mark_boxplot(color="#ac4261").encode(x="시장:N", y=alt.Y("금액:Q",title="수출액 (백만 달러)"))
        st.altair_chart(eda.properties(height=300), width="stretch")

with train:
    st.subheader("어떤 변수가 예측에 도움이 될까요?")
    st.write("목표변수 Y는 시장별 다음 분기 수출액입니다. 최근 3개월 대비 로그 변화율을 학습하고 달러 금액으로 환산합니다.")
    st.caption("기본 변수 X는 최근 3개월 수출 규모, 직전 3개월·전년 동기 대비 변화, 마지막 달과 3개월 평균의 차이입니다.")
    with st.form("ridge"):
        groups = st.multiselect("추가할 변수", [f.SEASON, f.OTHERS, f.FX], default=[f.SEASON])
        penalty = st.select_slider("릿지 회귀의 규제 강도", options=[1,10,30,100,300], value=30)
        st.caption("규제 강도가 높을수록 일부 변수의 계수가 지나치게 커지는 것을 억제합니다.")
        run = st.form_submit_button("선택한 변수로 학습", type="primary")
    if run:
        new = np.vstack([f.predict(t,tuple(groups),sales,penalty) for t in f.TEST[:4]])
        val = f.wape(actual[:4], new)
        base_error = f.wape(actual[:4], preds[f.TREND][:4])
        st.metric("판별용 2024년 WAPE", f"{val:.2f}%", f"{val-base_error:+.2f}%p (기본 변수 대비)", delta_color="inverse")
        st.write("선택한 모형으로 2024년 네 분기를 순서대로 예측했습니다. 실험은 보고서의 기준 모형과 분리됩니다.")
        st.dataframe(pd.DataFrame({"분기":[f.quarter(t) for t in f.TEST[:4]],
             "기준 실적월":[f.months[t] for t in f.TEST[:4]],
             "기본 변수 WAPE (%)":[round(f.wape(a,b),2) for a,b in zip(actual[:4],preds[f.TREND][:4])],
             "선택 변수 WAPE (%)":[round(f.wape(a,b),2) for a,b in zip(actual[:4],new)]}),
             hide_index=True, width="stretch")
    st.caption("계절성은 전년의 월별 패턴, 타 시장 흐름은 나머지 시장의 3개월 변화, 환율은 원·달러 3개월 평균의 변화를 사용합니다.")

with check:
    st.subheader("변수를 더 넣으면 예측이 나아질까요?")
    st.write("2024년 예측 오차가 가장 낮았던 ‘"+model+"’ 모형을 선택했습니다. 이후 7개 분기를 시간순으로 예측해 다시 평가했습니다.")
    records = []
    for m in f.MODELS:
        residual = (preds[m][4:] - actual[4:])/1e6
        records.append([m, f.wape(actual[:4],preds[m][:4]), f.wape(actual[4:],preds[m][4:]),
                        np.abs(residual).mean(), np.sqrt((residual**2).mean())])
    results = pd.DataFrame(records, columns=["모형","판별 WAPE (%)","재평가 WAPE (%)","MAE (백만 $)","RMSE (백만 $)"]).round(2)
    st.dataframe(results, width="stretch", hide_index=True)
    download(results, "모형별 검증표 저장", "models.csv")
    st.caption("판별은 2024년, 재평가는 2025년 1분기~2026년 3분기입니다. 개발 중 같은 평가 기간을 다시 살펴봤으므로 향후 성능은 새 실적으로 확인해야 합니다.")
    st.write("오차율(WAPE)은 예측 오차의 절댓값을 모두 더한 뒤 실제 수출액 합계로 나눈 비율입니다. 낮을수록 좋고, 수출액이 큰 시장의 영향이 큽니다.")
    with st.expander("변수와 학습 방법"):
        st.write("MAE는 한 시장·분기당 평균 절대오차입니다. RMSE는 큰 오차에 더 큰 가중치를 줍니다.")
        st.write("릿지 회귀는 기본 수출 흐름에 계절성, 타 시장 흐름, 환율을 순서대로 추가합니다.")
        st.write("시장별 계절추세 모형은 월별 계절성을 조정하고 전년 동기 대비 추세 일부를 반영한 9개월 평균과 4개월 평균을 60 대 40으로 섞은 뒤, 예측 분기의 계절성을 다시 반영합니다.")
        st.write("예측 때마다 확정된 기간까지만 학습합니다. 예를 들어 11월까지의 자료로 이듬해 1~3월을 예측하므로 12월 실적은 쓰지 않습니다. 과거 수치는 현재 공개된 개정값입니다.")

with matrix:
    st.subheader("수출이 증가한 시장을 얼마나 맞혔을까요?")
    st.caption("예측액과 실제액을 각각 전년 같은 분기와 비교합니다. 0% 초과를 증가로, 같거나 낮으면 비증가로 봅니다.")
    a,b = st.columns(2)
    method = a.selectbox("평가할 모형", f.MODELS, index=f.MODELS.index(model))
    threshold_pct = b.selectbox("전년 동기 대비 증가율 기준", [0,5,10,20,30], format_func=lambda q:f"{q}% 초과")
    cm, indicators, truth, decision = f.confusion(actual[4:], preds[method][4:], preds[f.SAME][4:], threshold_pct)
    (tn, fp), (fn, tp) = cm
    neg, pos = ("비증가", "증가") if not threshold_pct else ("기준 이하", "기준 초과")
    table = pd.DataFrame({"실제 / 예측":["실제 "+neg,"실제 "+pos],
                          "예측 "+neg:[f"TN　{tn}건", f"FN　{fn}건"],
                          "예측 "+pos:[f"FP　{fp}건", f"TP　{tp}건"], "합계":cm.sum(1)})
    st.dataframe(table, hide_index=True, width="stretch")
    for col, (name, score) in zip(st.columns(5),indicators.items()):
        col.metric(name, f"{score:.2f}%" if np.isfinite(score) else "해당 없음")
    st.write(f"실제 {pos} {tp+fn}건 중 {fn}건을 놓쳤습니다. 실제 {neg} {tn+fp}건 중 {fp}건을 {pos}로 잘못 예상했습니다.")
    st.info(f"모두 ‘{pos}’로 답해도 정확도는 {truth.mean()*100:.2f}%입니다. 놓친 시장(FN)과 잘못 선택한 시장(FP)도 함께 보세요.")
    st.caption(f"2025년 1분기~2026년 3분기 · {len(markets)}개 시장 × 7분기 = {truth.size}건. 2027년 전망은 포함하지 않았습니다.")
    rows = []
    for i,t in enumerate(f.TEST[4:]):
        for j, name in enumerate(markets):
            ref = preds[f.SAME][i+4,j]
            label = ("TN","FP","FN","TP")[int(truth[i,j])*2+int(decision[i,j])]
            rows.append([f.quarter(t),name,100*(actual[i+4,j]/ref-1),100*(preds[method][i+4,j]/ref-1),label])
    cases = pd.DataFrame(rows, columns=["분기","시장","실제 증감률 (%)","예측 증감률 (%)","판정"]).round(2)
    with st.expander("틀린 시장과 계산 근거"):
        only = st.checkbox("오분류만 보기",value=True)
        st.dataframe(cases[cases["판정"].isin(["FP","FN"])] if only else cases, hide_index=True, width="stretch")
        st.write("정밀도는 증가 예측 중 실제 증가한 비율, 재현율은 실제 증가 중 찾아낸 비율입니다. F1은 두 지표의 조화평균이며 특이도는 실제 비증가를 맞힌 비율입니다.")
        download(cases.assign(모형=method, 기준율=threshold_pct), "전체 판정 저장", "growth.csv")

with steps:
    st.subheader("분석에 적용한 데이터마이닝 8단계")
    lines = [
        ("데이터마이닝 목표 설정", "해외영업팀이 검토할 시장을 고르기 위해 다음 분기 수출액과 증가 여부를 예측합니다."),
        ("데이터 전처리", f"월과 시장을 정렬하고 중복·결측·금액 단위를 확인합니다. 현재 표에는 {sales.size:,}개 수출액이 있습니다."),
        ("데이터 탐색 및 시각화", "월별 추이와 상자그림, 상관계수로 수출 규모와 변동 폭을 비교합니다."),
        ("데이터 나누기", "최초 학습은 2020년 1월~2023년 11월, 판별은 2024년 네 분기, 재평가는 이후 일곱 분기입니다. 분기마다 이미 확인된 자료를 추가합니다."),
        ("변수 선정", "목표는 분기 수출액입니다. 과거 수출 추세·계절성·타 시장 흐름·환율을 검토하며 예측 대상 분기 실적을 입력에서 제외합니다."),
        ("데이터 마이닝 모델 개발", "단순 기준 두 가지, 릿지 회귀 네 가지, 시장별 계절추세 모형을 비교합니다."),
        ("결과 평가 및 모델 선정", f"판별 WAPE로 ‘{model}’ 모형을 골랐습니다. 금액 오차와 증가 여부 혼동행렬을 따로 평가합니다."),
        ("결과 해석 및 보고서 작성", "시장 비교에서 최소 예측액과 허용 오차를 선택하고 예상 증가액과 성장률을 검토한 뒤 결과를 내려받습니다.")]
    for number, (title, body) in enumerate(lines, 1):
        st.write(f"{number}. {title}")
        st.caption(body)
    st.caption("[분석 흐름 참고 · AI비즈니스연구소 고객 이탈 관리 2.0](https://aibusiness.quv.kr/module/board/read_form.html?bid=tQSl5y&aid=GgeQFR&pn=11)")
st.divider()
st.caption("한국의 기초·미용 화장품류(HS 330499) 수출 흐름을 비교합니다. 현지 소비자 판매량이나 개별 기업의 매출·수익을 예측하지 않습니다.")
st.caption("[관세청 통계 항목](https://www.data.go.kr/data/15100475/openapi.do)　·　[월별 수출액 재집계표 AIP](https://www.aesthetic-intelligence.ai/trade/cosmetics)　·　[환율 FRED](https://fred.stlouisfed.org/series/EXKOUS)")
if st.button("로그아웃"):
    st.session_state.clear()
    st.rerun()
