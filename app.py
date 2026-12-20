"""한국 기초·미용 화장품류의 수출액과 성장 여부를 따로 추정하는 Streamlit 앱."""
import hashlib
import hmac
from dataclasses import asdict
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import forecast as f
import models as m
from data_ui import render_data

st.set_page_config(page_title="K-뷰티 수출시장 탐색", layout="wide")
st.html("""<style>
.stMainBlockContainer {max-width:1180px;padding-top:3.35rem;padding-bottom:3rem;}
h1,h2,h3,[data-testid="stMetricValue"] {font-weight:500!important;letter-spacing:-.035em}
.tag {color:#962e51;letter-spacing:.11em;font-size:.8rem}
[data-testid="stMetric"] {padding:.85rem 1rem;background:#fcf2f5;border-radius:10px;color:#371b2b}
[data-testid="stMetricLabel"] p {color:#75364f}
[data-baseweb="tab-list"] {gap:1.2rem}
[data-baseweb="tab"] p {font-size:1rem}
@media(max-width:750px){[data-baseweb="tab-list"]{gap:.7rem}}
</style>""")
st.html('<div class="tag">K–BEAUTY　 /　 TRADE OUTLOOK　　 2027 Q1</div>')
if not st.session_state.get("ok"):
    st.title("K-뷰티 수출시장 탐색")
    st.write("한국 기초·미용 화장품류의 18개 수출시장에서 예상 수출액과 성장 가능성을 비교합니다.")
    with st.form("entry", clear_on_submit=True):
        pw = st.text_input("접속 비밀번호", type="password")
        if st.form_submit_button("시장 분석 열기", type="primary"):
            if hmac.compare_digest(hashlib.sha256(pw.encode()).hexdigest(),
                                   "3d9923eb6d93ee4103931b99d2c734a76b9aaed2731512a2401175d2dfc204f2"):
                st.session_state.ok = True
                st.rerun()
            else:
                st.error("비밀번호가 일치하지 않습니다.")
    st.stop()

PLUM, TEAL, OCHRE = "#A52F5B", "#207374", "#AF722F"
palette = alt.Scale(domain=list(m.CLASSES), range=[PLUM, TEAL, OCHRE])


def download(df, label, file):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"),
                       file+".csv", "text/csv", on_click="ignore")


def percent(n):
    return f"{n:.2f}%" if np.isfinite(n) else "계산 불가"


def chart(fig, height):
    st.altair_chart(fig.properties(height=height), width="stretch", theme=None)


st.title("K-뷰티 수출시장 탐색")
st.caption("2027년 1분기 전망　 /　 수출액은 달러로, 성장 가능성은 분류 점수로 비교합니다.")
home, data, setup, sales_tab, growth_tab, guide = st.tabs([
    "시장 비교", "데이터 준비", "변수와 학습", "수출액 예측", "성장 분류", "분석 8단계"])

with data:
    st.caption("수업용 공개 앱입니다. 개인 정보나 비공개 거래 자료는 업로드하지 마세요.")
    markets, raw, clean, source = render_data()

with setup:
    st.subheader("입력변수 선택과 모형 설정")
    st.write("수출액 예측의 목표는 다음 분기 수출액 합계입니다. 성장 분류의 목표는 전년 동기 대비 증가율이 설정한 기준을 넘는지 여부입니다.")
    with st.expander("입력변수 정의와 계산 방법"):
        st.dataframe(pd.DataFrame({"변수": m.X_NAMES, "계산 방법": m.DESCRIPTIONS}),
                     hide_index=True, width="stretch")
        st.caption("규모와 비율에는 자연로그를 사용합니다. 최근 기간은 예측 직전 확정월까지입니다.")
    with st.form("train_options"+str(st.session_state.get("reset_id", 0))):
        left, right = st.columns(2)
        vx = left.multiselect("수출액 예측 X · 사용자 릿지", m.X_NAMES, default=m.DEFAULTS)
        gx = right.multiselect("성장 분류 X · 세 모형 공통", m.X_NAMES, default=m.DEFAULTS)
        left.caption("선택한 변수로 릿지 회귀를 학습합니다. 비교용 7개 모형은 각자 정해진 입력을 씁니다.")
        right.caption("로지스틱 회귀, 의사결정나무, 신경망이 동일한 X로 성장 여부를 직접 학습합니다.")
        a, b = st.columns(2)
        rate = a.selectbox("성장 기준 · 전년 동기 대비", [0, 5, 10, 20, 30],
                           format_func=lambda z: f"{z}% 초과")
        split = b.selectbox("Test Set 시작 분기", [4, 2, 6, 8],
                            format_func=lambda z: f.quarter(f.EVAL_ORIGINS[z]))
        st.caption("2024년 1분기부터 Test Set 시작 직전까지가 Validation Set입니다. 각 분기 예측 당시 확정된 실적만 학습에 씁니다.")
        a, b, c = st.columns(3)
        alpha = a.selectbox("릿지 규제 강도", [30, 1, 10, 100, 300])
        penalty = b.selectbox("로지스틱 C", [1.0, 0.01, 0.1, 10.0])
        depth = c.selectbox("나무 최대 깊이", [4, 2, 3, 5, 6, 8])
        a, b, c = st.columns(3)
        hidden = a.selectbox("신경망 은닉층 뉴런 수", [8, 4, 12, 16, 24])
        seed = b.number_input("난수 시드", 0, 9999, 42)
        coding = c.selectbox("수출시장 변수 인코딩", ["원핫", "정수"])
        st.caption("‘수출시장’을 선택하면 시장 구분에 적용합니다. 정수 코드는 순서로 해석될 수 있어 원핫을 권합니다.")
        train = st.form_submit_button("두 분석 다시 학습", type="primary")
    if train and (not vx or not gx):
        st.error("분석별로 입력변수가 하나 이상 필요합니다. 기존 학습 결과를 유지합니다.")
        train = False
    if train:
        st.session_state["options"] = m.Options(tuple(vx), tuple(gx), alpha, rate, split,
                                               penalty, depth, hidden, seed, coding)
    if st.button("학습 설정을 기본값으로 복원"):
        st.session_state.pop("options", None)
        st.session_state.pop("result", None)
        st.session_state["reset_id"] = st.session_state.get("reset_id", 0)+1
        st.rerun()

opt = st.session_state.get("options", m.Options())
key = hashlib.sha256(raw.tobytes()+clean.tobytes()+repr(("split-v2", markets, opt)).encode()).hexdigest()
if train or key != st.session_state.get("key") or "result" not in st.session_state:
    with st.spinner("분기별로 학습과 예측을 반복해 두 분석을 검증합니다."):
        try:
            result = m.run(raw, clean, opt)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
            st.error(f"학습 데이터 오류 · {err}")
            st.stop()
    st.session_state.update(result=result, key=key, amount_choice=result["winner"],
                            growth_choice=result["best"], probability=50)

res = st.session_state.result
window = res["test"]
first = f.quarter(f.EVAL_ORIGINS[opt.split])
last = f.quarter(f.EVAL_ORIGINS[-1])
endval = f.quarter(f.EVAL_ORIGINS[opt.split-1])
ntest = int(res["valid"][window].sum())
nval = int(res["valid"][:opt.split].sum())
period = f"{first}~{last}"
criterion = f"전년 동기 대비 {opt.growth}% 초과"
with setup:
    if train:
        st.success("학습 완료. 수출액 예측에서 사용자 릿지를 선택해 시장 비교에 적용할 수 있습니다.")
    st.write(f"Validation Set에서 선정한 모형은 수출액 ‘{res['winner']}’, 성장 ‘{res['best']}’입니다.")
    st.caption(f"적용한 변수 수　 수출액 {len(opt.value_x)}개 · 분류 {len(opt.growth_x)}개　 /　 {criterion}")
    st.write("분기별 데이터 나누기")
    st.caption("Training Set (학습 데이터)으로 모형을 학습하고, Validation Set (검증 데이터)으로 모형을 고릅니다. "
               "선택한 모형의 성능은 Test Set (테스트 데이터)에서 평가합니다.")
    sizes = res["sizes"].copy()
    sizes.insert(0, "구간", ["Validation Set"]*opt.split + ["Test Set"]*(len(f.EVAL_ORIGINS)-opt.split) + ["전망"])
    st.dataframe(sizes, width="stretch", hide_index=True)
    st.caption("학습 건수는 매 분기 Training Set에 포함된 월별 기준시점과 시장의 조합 수입니다. 학습용 3개월 실적은 일부 겹칠 수 있습니다. "
               "Validation Set과 Test Set의 예측 대상 분기는 서로 겹치지 않습니다. 2027년 전망은 평가에서 제외합니다.")
    with st.expander("현재 적용한 설정과 저장"):
        conf = pd.DataFrame({"항목": ["수출액 X", "성장 X", "릿지 규제", "성장 기준 (%)", "Validation Set 분기 수",
                                    "로지스틱 C", "나무 깊이", "은닉 뉴런", "시드", "시장 인코딩"],
                             "값": [", ".join(v) if isinstance(v, tuple) else str(v)
                                   for v in asdict(opt).values()]})
        st.dataframe(conf, hide_index=True, width="stretch")
        download(conf, "학습 조건 저장", "settings")
        download(sizes, "분할표 저장", "origins")
if res["notes"]:
    st.warning(" / ".join(res["notes"]))

with sales_tab:
    st.subheader("다음 분기 수출액 예측")
    st.write(f"Validation WAPE가 가장 낮은 모형은 ‘{res['winner']}’입니다. 모형을 바꾸면 시장 비교의 예상 금액도 바뀝니다.")
    reg = st.selectbox("시장 비교에 적용할 수출액 모형", list(res["amounts"]), key="amount_choice")
    st.caption("직접 선택한 입력변수는 ‘사용자 릿지’에 적용됩니다. Test Set 기간은 " + period + "입니다.")
    perf = res["reg"].rename_axis("모형").reset_index()
    a, b, c = st.columns(3)
    rr = res["reg"].loc[reg]
    a.metric("Validation WAPE", percent(rr["Validation WAPE"]))
    b.metric("Test WAPE", percent(rr["Test WAPE"]))
    c.metric("Test MAE (평균 절대오차)", f'{rr["MAE"]:.2f}백만 달러')
    st.dataframe(perf.round(2), hide_index=True, width="stretch")
    st.caption("WAPE(%)는 절대오차 합계를 실제액 합계로 나눈 비율입니다. MAE와 RMSE는 Test Set 기준이며 단위는 백만 달러입니다. "
               "RMSE는 큰 오차에 더 민감합니다. 모두 작을수록 좋습니다.")
    bars = alt.Chart(perf).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Test WAPE:Q", title="Test WAPE (%)"),
        y=alt.Y("모형:N", sort="x", title=None),
        color=alt.condition(alt.datum["모형"] == reg, alt.value(PLUM), alt.value("#B6C9CB")),
        tooltip=["모형", alt.Tooltip("Test WAPE:Q", format=".2f")])
    chart(bars, 225)
    with st.expander("예측 방식과 변수의 차이"):
        st.write("최근 3개월과 작년 같은 분기는 단순 비교 기준입니다. 수출 흐름 릿지는 규모와 변화율 등 "
                 "4가지 변수로 시작해 계절성, 타 시장 흐름, 환율 순서로 입력을 늘립니다.")
        st.write("사용자 릿지는 선택한 변수로 최근 3개월 합계 대비 목표 분기 금액의 로그 변화율을 학습합니다. "
                 "예측한 변화율을 금액으로 환산할 때 최근 합계를 사용합니다.")
        st.write("시장별 계절추세는 월별 계절성을 조정한 뒤 전년 대비 추세를 일부 반영한 최근 9개월과 "
                 "4개월 평균을 60 대 40으로 섞고 예측할 분기의 계절성을 반영합니다.")
        st.caption("예측 때마다 당시까지 확정된 실적만 사용합니다. 개정된 통계로 평가해 최초 공표본과 차이가 있을 수 있습니다.")
    st.divider()
    market = st.selectbox("시장별 실제액과 예측액", markets)
    j = markets.index(market)
    detail = pd.DataFrame({"분기": [f.quarter(t) for t in f.EVAL_ORIGINS[window]],
                           "실제": res["actual"][window, j]/1e6,
                           "예측": res["amounts"][reg][window, j]/1e6})
    lines = alt.Chart(detail.melt("분기", var_name="구분", value_name="수출액")).mark_line(
        point=True, strokeWidth=2.5).encode(
        x=alt.X("분기:N", sort=None, title=None, axis=alt.Axis(labelAngle=-25)),
        y=alt.Y("수출액:Q", title="백만 달러"),
        color=alt.Color("구분:N", scale=alt.Scale(domain=["실제", "예측"], range=[TEAL, PLUM])),
        tooltip=["분기", "구분", alt.Tooltip("수출액:Q", format=",.2f")])
    chart(lines, 235)
    st.dataframe(detail.assign(오차=detail["예측"]-detail["실제"]).round(2), hide_index=True, width="stretch")
    st.caption("오차는 예측액에서 실제액을 뺀 값입니다. 실측이 빠진 분기는 금액 오차 계산에서 제외합니다.")
    a, b = st.columns(2)
    with a:
        download(perf.round(5), "수출액 모형 비교표 저장", "amount_models")
    with b:
        download(m.history(res, markets).round(2), "전체 분기 예측액 저장", "amount_history")

with growth_tab:
    st.subheader("전년 동기 대비 성장 여부 분류")
    st.write(f"성장의 정의는 {criterion}입니다. 세 분류기는 과거 성장 여부를 직접 학습합니다.")
    a, b = st.columns(2)
    clf = a.selectbox("시장 비교에 적용할 분류 모형", m.CLASSES, key="growth_choice")
    cutoff = b.slider("성장 판정선 (%)", 5, 95, step=5, key="probability")/100
    st.caption(f"성장 점수가 {cutoff:.0%} 이상이면 성장으로 판정합니다. 판정선을 바꾸면 예측 분류만 달라집니다. "
               "성장의 정의는 ‘변수와 학습’에서 바꿀 수 있습니다.")
    metrics, roc, truth, scores = m.evaluate_growth(res, cutoff)
    row = metrics.loc[clf]
    st.write(f"혼동행렬　 /　{clf}　·　Test Set　·　{period}　·　{ntest}건")
    cm = row[["TN", "FP", "FN", "TP"]].to_numpy(dtype=int).reshape(2, 2)
    (tn, fp), (fn, tp) = cm
    matrix = pd.DataFrame({"실제 / 예측": ["실제 비성장", "실제 성장", "전체"],
                           "예측 비성장": [f"TN　{tn}건", f"FN　{fn}건", str(tn+fn)],
                           "예측 성장": [f"FP　{fp}건", f"TP　{tp}건", str(fp+tp)],
                           "합계": [tn+fp, fn+tp, ntest]})
    st.dataframe(matrix, hide_index=True, width="stretch")
    for col, name in zip(st.columns(5), ["정확도", "정밀도", "재현율", "F1", "특이도"]):
        col.metric(name, percent(row[name]))
    st.write(f"실제 성장 {tp+fn}건 중 {fn}건을 비성장으로, 실제 비성장 {tn+fp}건 중 {fp}건을 성장으로 분류했습니다.")
    st.caption(f"모든 사례를 성장으로 예측한 정확도는 {truth.mean()*100:.2f}%입니다. "
               "특이도는 실제 비성장 중 비성장으로 맞힌 비율입니다. 2027년 전망은 평가에서 제외했습니다.")
    with st.expander("시장별 오분류 내역"):
        detail = m.cases(res, markets, clf, cutoff)
        errors = st.checkbox("오분류만 보기", True)
        subset = detail[detail["판정"].isin(["FP", "FN"])] if errors else detail
        st.dataframe(subset.round(2), hide_index=True, width="stretch")
        st.caption("정밀도는 성장으로 예측한 것 중 실제 성장 비율, 재현율은 실제 성장 중 발견한 비율입니다. "
                   "F1은 두 지표의 조화평균입니다. 분모가 0인 지표는 표시하지 않습니다.")
        download(detail.assign(모형=clf, 성장기준=opt.growth, 판정선=cutoff*100).round(4),
                 "전체 판정 저장", "growth_cases")
    st.divider()
    st.subheader("세 분류기의 성능 비교")
    st.write(f"Validation Set은 2024년 1분기~{endval}입니다. Validation AUC를 기준으로 ‘{res['best']}’를 선택했습니다.")
    st.caption("Validation AUC를 제외한 성능 지표와 혼동행렬은 Test Set에서 계산했습니다.")
    comp = metrics.rename_axis("모형").reset_index()
    st.dataframe(comp.round(4), width="stretch", hide_index=True)
    st.caption("정확도부터 특이도까지는 % 단위입니다. TN·FP·FN·TP는 건수입니다.")
    metric = st.radio("그래프로 비교할 지표", ["정확도", "정밀도", "재현율", "F1", "특이도"], horizontal=True)
    fig = alt.Chart(comp).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(metric+":Q", title=metric+" (%)", scale=alt.Scale(domain=[0,100])),
        y=alt.Y("모형:N", title=None), color=alt.Color("모형:N", scale=palette, legend=None),
        tooltip=["모형", alt.Tooltip(metric+":Q", format=".2f")])
    chart(fig, 100)
    st.subheader("ROC 곡선과 AUC")
    if roc.empty:
        st.info("실제 결과가 한 종류뿐이라 Test Set의 ROC와 AUC를 계산할 수 없습니다.")
    else:
        st.caption("가로축은 위양성률, 세로축은 재현율입니다. "
                   "ROC 곡선 아래 면적(AUC)이 1에 가까울수록 성장과 비성장을 잘 구분합니다.")
        a, b = st.columns([2, 1])
        base = alt.Chart(pd.DataFrame({"x":[0,1], "y":[0,1]})).mark_line(
            strokeDash=[5,4], color="#8e8a8a").encode(x=alt.X("x:Q", title="위양성률", axis=alt.Axis(tickCount=6)),
                                                     y=alt.Y("y:Q", title="재현율"))
        curves = alt.Chart(roc).mark_line(strokeWidth=2.2).encode(
            x=alt.X("위양성률:Q", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(tickCount=6)),
            y=alt.Y("재현율:Q", scale=alt.Scale(domain=[0,1])),
            order="순서:Q", color=alt.Color("모형:N", scale=palette, legend=alt.Legend(orient="bottom")),
            tooltip=["모형", "위양성률", "재현율"])
        with a:
            chart(base+curves, 275)
        with b:
            for name in m.CLASSES:
                st.metric(name+" · Test AUC", f'{metrics.at[name, "Test AUC"]:.4f}')
            download(roc, "ROC 좌표 저장", "growth_roc")
    download(comp.assign(성장기준=opt.growth, 판정선=cutoff*100).round(6),
             "세 모형 성능과 혼동행렬 저장", "growth_models")
    st.subheader("의사결정나무 변수 중요도")
    imp = res["importance"].rename("중요도").rename_axis("변수").reset_index()
    if imp["중요도"].sum() > 0:
        bars = alt.Chart(imp).mark_bar(color=TEAL, cornerRadiusEnd=4).encode(
            x=alt.X("중요도:Q", title="불순도 감소 기여율 (%)", axis=alt.Axis(tickCount=8)),
            y=alt.Y("변수:N", sort="-x", title=None),
            tooltip=["변수", alt.Tooltip("중요도:Q", format=".2f")])
        chart(bars, max(85, len(imp)*28))
    else:
        st.info("선택한 조건에서 나무가 분기하지 않아 변수별 기여도를 구분하기 어렵습니다.")
    st.caption("2026년 11월까지 학습한 전망용 나무에서 구한 값입니다. 원핫 열은 변수별로 합산합니다. "
               "변수의 인과 효과나 다른 모형의 가중치를 뜻하지 않습니다.")
    download(imp.round(5), "나무 변수 중요도 저장", "tree_importance")

with home:
    results = m.outlook(res, markets, reg, clf, cutoff)
    st.caption(f"{source}　·　{len(markets)}개 시장　·　{reg} × {clf}　·　{criterion}　·　판정선 {cutoff:.0%}")
    left, right = st.columns([3, 1])
    goal = left.radio("영업 우선순위", ["수출 규모", "증가액", "증가율", "성장 점수"], horizontal=True)
    scope = right.selectbox("분석 결과", ["전체 시장", "두 분석이 엇갈린 시장", "성장으로 분류한 시장"])
    with st.expander("최소 예측액과 허용 오차 설정"):
        a, b = st.columns(2)
        minimum = a.number_input("최소 예측액 (백만 달러)", 0, 1000000, 0, step=10)
        maxerr = b.selectbox("허용할 과거 오차율", [None, 10, 15, 20, 25, 30],
                             format_func=lambda n: "제한 없음" if n is None else f"{n}% 이하")
    order = "예측액" if goal == "수출 규모" else goal
    keep = (results["예측액"] >= minimum) & results[order].notna()
    if maxerr is not None:
        keep &= results["과거 오차율"] <= maxerr
    if scope == "두 분석이 엇갈린 시장":
        keep &= results["두 분석"] == "엇갈림"
    if scope == "성장으로 분류한 시장":
        keep &= results["분류 판정"] == "기준 초과"
    shown = results[keep].sort_values(order, ascending=False).reset_index(drop=True)
    if shown.empty:
        st.info("선택한 범위에서 최소 예측액과 허용 오차 조건을 충족하는 시장이 없습니다.")
    else:
        top = shown.iloc[0]
        a, b, c, d = st.columns(4)
        a.metric(f"{goal} 1위 · {len(shown)}곳 중", top["시장"])
        b.metric("예측액 (백만 달러)", f'{top["예측액"]:,.1f}')
        c.metric("전년 동기 대비", f'{top["증가율"]:+.1f}%' if np.isfinite(top["증가율"]) else "비교 불가")
        d.metric("성장 점수", f'{top["성장 점수"]:.1f}%')
        st.caption("증가율은 수출액 모형이 예측한 변화 폭입니다. 성장 점수는 별도 분류기가 성장 기준을 넘을 것으로 본 "
                   "확률 추정치이며, 실제 발생 빈도와 일치하도록 보정한 값은 아닙니다.")
        ranks, note = st.columns([1.55, 1], gap="large")
        with ranks:
            unit = "%" if order in ("증가율", "성장 점수") else "백만 달러"
            ranking = alt.Chart(shown.head(6)).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X(order+":Q", title=f"{order} ({unit})"), y=alt.Y("시장:N", sort="-x", title=None),
                color=alt.condition(alt.datum["시장"] == str(top["시장"]), alt.value(PLUM), alt.value("#639692")),
                tooltip=["시장", alt.Tooltip(order+":Q", format=".2f"), "두 분석"])
            chart(ranking, min(6, len(shown))*32+15)
        with note:
            st.write("영업 전에 확인할 시장")
            diff = shown[shown["두 분석"] == "엇갈림"]
            if len(diff):
                case = diff.iloc[0]
                st.text(f'{case["시장"]}    예상 증가율 {case["증가율"]:+.1f}%\n'
                        f'성장 점수 {case["성장 점수"]:.1f}%    ·    판정선 {cutoff:.0%}')
                st.caption("수출액 전망과 성장 판정이 엇갈립니다. 재고를 늘리기 전 현지 주문량과 재주문 계획을 확인할 필요가 있습니다.")
            else:
                st.caption("현재 조건에서 비교 가능한 두 분석의 판단이 같습니다. "
                           "증가율은 전년 수출 규모와 예상 증가액을 함께 고려해 해석합니다.")
            st.caption("‘수출액 예측’과 ‘성장 분류’에서 모형을 바꿔 비교할 수 있습니다.")
        st.dataframe(shown, hide_index=True, width="stretch",
                     column_config={**{col: st.column_config.NumberColumn(col, format="%.1f")
                                       for col in ["예측액", "전년 동기", "증가액"]},
                                    **{col: st.column_config.NumberColumn(col, format="%.1f%%")
                                       for col in ["증가율", "성장 점수", "과거 오차율"]}})
        st.caption(f"금액은 백만 달러, 과거 오차율은 Test Set({period})의 시장별 WAPE입니다. "
                   "전년 실적이 누락되면 증가율과 두 분석의 일치 여부를 계산하지 않습니다.")
        named = shown.rename(columns={n:n+" (백만 USD)" for n in ["예측액", "전년 동기", "증가액"]})
        download(named.assign(수출액모형=reg, 분류모형=clf, 성장기준=opt.growth, 판정선=cutoff*100).round(5),
                 "선택한 시장 결과 저장", "Kbeauty_2027Q1")

with guide:
    st.subheader("데이터마이닝 8단계")
    lines = [
        ("목표 설정", "해외영업팀이 검토할 시장을 고릅니다. 분기 수출액과 성장 여부를 서로 다른 목표로 둡니다."),
        ("데이터 전처리", "월·단위를 맞추고 결측과 이상치를 점검합니다. 과거 정보로만 입력을 보정하고 평가에는 실측을 씁니다."),
        ("데이터 탐색 및 시각화", "데이터 준비에서 첫 Training Set의 추세와 분포, 상관 히트맵을 확인합니다."),
        ("데이터 나누기", f"첫 Training Set (학습 데이터)은 2020년 1월부터 2023년 11월까지의 실적으로 만듭니다. "
                         f"성장 분류에 쓰는 Validation Set (검증 데이터)은 2024년 1분기부터 {endval}까지 {nval}건, "
                         f"Test Set (테스트 데이터)은 {first}부터 {last}까지 {ntest}건입니다."),
        ("변수 선정", "수출액 릿지와 성장 분류에 쓸 변수를 각각 고릅니다. 예측 대상 분기의 정보는 입력에서 제외합니다."),
        ("데이터 마이닝 모델 개발", "분기마다 학습 기간을 늘립니다. 수출액은 8개 방법, 성장 여부는 3개 분류기로 예측합니다."),
        ("결과 평가 및 모델 선정", "수출액은 Validation WAPE가 가장 낮은 모형, 성장 분류는 Validation AUC가 가장 높은 모형을 고릅니다. "
                               "Test Set에서 수출액 예측 오차와 성장 분류 혼동행렬을 확인합니다."),
        ("결과 해석 및 보고서 작성", "두 분석의 판단이 엇갈리는 시장과 과거 오차를 확인하고 우선 검토할 시장을 저장합니다.")]
    for number, (title, body) in enumerate(lines, 1):
        st.write(f"{number}. {title}")
        st.caption(body)
    st.info("기본 분석은 HS 330499 한국 기초·미용 화장품류의 18개 시장을 다룹니다. "
            "개발 중 같은 과거 기간을 여러 번 확인했으므로, 미래 성능은 새 실적으로 평가해야 합니다.")
    st.caption("[분석 흐름 참고 · AI비즈니스연구소 고객 이탈 관리 2.0]"
               "(https://aibusiness.quv.kr/module/board/read_form.html?bid=tQSl5y&aid=GgeQFR&pn=11)")

st.divider()
st.caption("기본 자료는 한국의 수출 통계입니다. 현지 소매 매출이나 개별 기업의 이익을 뜻하지 않습니다.")
st.caption("[관세청 통계 항목](https://www.data.go.kr/data/15100475/openapi.do)　·　"
           "[AIP 월별 수출액](https://www.aesthetic-intelligence.ai/trade/cosmetics)　·　"
           "[FRED 원·달러 환율](https://fred.stlouisfed.org/series/EXKOUS)")
if st.button("로그아웃"):
    st.session_state.clear()
    st.rerun()
