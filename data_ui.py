"""월별 수출 자료 불러오기, 과거 관측값만 쓰는 전처리, 탐색 그래프."""
import csv
from datetime import date
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import forecast as f


class DataError(ValueError):
    """업로드한 셀의 내용을 그대로 노출하지 않는 형식 안내."""


def excel_rows(payload, suffix):
    """첫 시트의 값만 읽는다. 외부 연결과 매크로는 실행하지 않는다."""
    if suffix == "xlsx":
        import openpyxl

        with ZipFile(BytesIO(payload)) as archive:
            files = archive.infolist()
            if len(files) > 256 or sum(info.file_size for info in files) > 16_000_000:
                raise DataError("압축을 푼 엑셀이 너무 큽니다. 필요한 시트만 CSV로 저장하세요.")
        if not openpyxl.DEFUSEDXML:
            raise DataError("엑셀을 읽는 데 필요한 defusedxml이 없습니다. CSV로 올려 주세요.")
        book = openpyxl.load_workbook(BytesIO(payload), read_only=True, keep_links=False)
        try:
            sheet = book.worksheets[0]
            if (sheet.max_column or 0) > 256 or (sheet.max_row or 0) > 1000:
                raise DataError("첫 시트에 월과 수출액 열만 남겨 주세요. 빈 서식도 지워 주세요.")
            for row in sheet.rows:
                if any(c.data_type in ("f", "e") for c in row):
                    raise DataError("수식 또는 오류가 있습니다. 계산 결과를 값으로 붙여넣어 주세요.")
                yield [c.value for c in row]
        finally:
            book.close()
    else:
        import xlrd

        book = xlrd.open_workbook(file_contents=payload, on_demand=True, ragged_rows=True)
        try:
            sheet = book.sheet_by_index(0)
            if sheet.nrows > 1000:
                raise DataError("첫 시트의 83개월 자료만 남겨 주세요.")
            for i in range(sheet.nrows):
                row = []
                for c in sheet.row(i):
                    if c.ctype in (xlrd.XL_CELL_ERROR, xlrd.XL_CELL_BOOLEAN):
                        raise DataError("엑셀의 오류나 논리값을 실제 금액으로 고쳐 주세요.")
                    if c.ctype == xlrd.XL_CELL_DATE:
                        row.append(xlrd.xldate_as_datetime(c.value, book.datemode))
                    else:
                        row.append(c.value)
                yield row
        finally:
            book.release_resources()


def read_rows(payload, suffix):
    if not 0 < len(payload) <= 2_000_000:
        raise DataError("내용이 있는 2MB 이하 파일을 올려 주세요.")
    if suffix not in ("csv", "xlsx", "xls"):
        raise DataError("CSV, XLSX, XLS 중 하나를 선택하세요.")
    try:
        if suffix == "csv":
            try:
                text = payload.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = payload.decode("cp949")
            source = csv.reader(StringIO(text, newline=""), strict=True)
        else:
            source = excel_rows(payload, suffix)
        rows = []
        for i, row in enumerate(source):
            if i >= 1000 or len(row) > 256:
                raise DataError("월별 수출액 표만 남겨 주세요. 예시 양식은 83개월, 최대 50개 시장입니다.")
            if any(v is not None and str(v).strip() for v in row):
                rows.append(row)
        if len(rows) < 2:
            raise DataError("첫 행에 열 이름을 넣고 두 번째 행부터 월별 수출액을 넣어 주세요.")
        if suffix != "csv":
            # 엑셀의 비어 있는 서식 열을 제외하고 행 끝의 빈칸은 결측값으로 유지한다.
            width = max(j+1 for row in rows for j, v in enumerate(row)
                        if v is not None and str(v).strip())
            rows = [(row+[None]*width)[:width] for row in rows]
        return rows
    except DataError:
        raise
    except Exception as err:
        raise DataError("파일을 읽을 수 없습니다. 암호나 수식을 제거하고 예시 형식으로 다시 저장하세요.") from err


def month_key(value):
    if isinstance(value, date):
        return value.strftime("%Y-%m")
    txt = str(value).strip().removesuffix(".0").removesuffix(" 00:00:00")
    parts = re.fullmatch(r"(\d{4})[-./]?(\d{1,2})(?:[-./](\d{1,2}))?", txt)
    if parts:
        y, m, d = parts.groups()
        try:
            return date(int(y), int(m), int(d or 1)).strftime("%Y-%m")
        except ValueError:
            pass
    raise DataError("첫 열에는 2020-01처럼 연도와 월을 입력하세요. 날짜도 사용할 수 있습니다.")


def dollars(value, row, col):
    txt = "" if value is None else str(value).strip().upper()
    if txt in ("", "NA", "N/A", "NULL", "NAN"):
        return np.nan
    # 천 단위 쉼표만 허용한다. 잘못 입력한 1,25가 125로 바뀌지 않게 한다.
    if re.fullmatch(r"(?:USD|\$)?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:USD)?", txt):
        amount = float(re.sub(r"[$,]|USD", "", txt).strip())
        if 1 <= amount <= 1e12:
            return amount
    raise DataError(f"{row}행 {col}열의 금액을 확인하세요. 1~1조 달러 또는 빈칸을 입력하세요.")


def load_table(payload, suffix):
    header, *rows = read_rows(payload, suffix.lower().lstrip("."))
    if str(header[0]).strip().lower() not in ("month", "월", "연월"):
        raise DataError("첫 열의 제목은 month로, 그다음 열은 시장 이름으로 지정하세요.")
    names = [unicodedata.normalize("NFKC", str(v or "")).strip() for v in header[1:]]
    if not 2 <= len(names) <= 50:
        raise DataError("시장 열을 2개 이상 50개 이하로 구성하세요.")
    if len({v.casefold() for v in names}) != len(names):
        raise DataError("시장 이름이 중복됩니다. 시장마다 한 열만 남겨 주세요.")
    for name in names:
        if (not name or len(name) > 35 or not name[0].isalnum()
                or name.casefold() in ("month", "월", "연월", "시장", "index")
                or not all(c.isalnum() or c in " .()-·&'" for c in name)):
            raise DataError("시장명은 문자나 숫자로 시작하는 35자 이내로 입력하세요. 월·시장 등 열 제목은 제외하세요.")
    monthly = {}
    for i, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise DataError(f"{i}행의 열 수가 다릅니다. CSV에서 쉼표가 있는 금액은 큰따옴표로 감싸세요.")
        month = month_key(row[0])
        if month not in f.months:
            raise DataError("입력 범위는 2020-01부터 2026-11까지입니다. 다른 기간의 행은 제외하세요.")
        if month in monthly:
            raise DataError(f"{month} 자료가 중복됩니다. 이중 집계를 막기 위해 월별 한 행만 허용합니다.")
        monthly[month] = [dollars(v, i, j) for j,v in enumerate(row[1:], 2)]
    omitted = [m for m in f.months if m not in monthly]
    raw = np.array([monthly.get(m, [np.nan]*len(names)) for m in f.months], dtype=float)
    if np.isnan(raw[0]).any():
        raise DataError("첫 달인 2020-01은 과거 값이 없어 채울 수 없습니다. 모든 시장의 첫 달 금액을 입력하세요.")
    return names, raw, omitted


FILL = ["직전 관측값", "과거 평균", "과거 중앙값"]
IQR = "사분위 범위(IQR)"
PCT = "백분위수"


def preprocess(raw, fill=FILL[0], method=IQR, strength=1.5, adjust=False):
    """한 달씩 과거 자료만 참조한다. 실제 금액과 추정값을 분리해 둔다."""
    low, high = np.full_like(raw, np.nan, dtype=float), np.full_like(raw, np.nan, dtype=float)
    probs = [.25, .75] if method == IQR else [strength/100, 1-strength/100]
    for i in range(6, len(raw)):
        history = raw[max(0, i-12):i]
        valid = np.isfinite(history).sum(axis=0) >= 6
        if valid.any():
            a, b = np.nanquantile(history[:, valid], probs, axis=0)
            gap = strength * (b-a) if method == IQR else 0
            low[i,valid], high[i,valid] = np.maximum(a-gap, 0), b+gap
    flags = (raw < low) | (raw > high)
    corrected = raw.copy()
    if adjust:
        corrected[flags] = np.clip(raw[flags], low[flags], high[flags])
    values = pd.DataFrame(corrected)
    if fill == FILL[0]:
        clean = values.ffill()
    else:
        history = values.shift(1).expanding()
        clean = values.fillna(history.mean() if fill == FILL[1] else history.median())
    clean = clean.to_numpy(dtype=float, copy=True)
    if not np.isfinite(clean).all() or (clean <= 0).any():
        raise DataError("결측을 보완할 수 없습니다. 첫 달의 금액을 확인하세요.")
    return clean, flags, low, high


def preview(frame):
    with st.expander("원자료 · 열 정보 · 기술통계"):
        choice = st.radio("미리보기", ["월별 원자료", "열 정보", "기술통계"],
                          horizontal=True, key="du_preview")
        if choice == "월별 원자료":
            table = frame.reset_index()
            st.caption("전체 기간의 월별 수출액입니다. 단위는 미국 달러이며 누락된 값은 비워 둡니다.")
        elif choice == "열 정보":
            table = pd.DataFrame({
                "열 이름": ["month", *frame.columns], "자료형": ["연월"]+["실수 (USD)"]*len(frame.columns),
                "관측 수": [len(frame), *frame.count()], "결측 수": [0, *frame.isna().sum()],
                "결측률 (%)": [0, *(frame.isna().mean()*100).round(2)]})
        else:
            table = frame.describe().T.rename_axis("시장").reset_index()
            table.columns = ["시장", "관측 월", "평균", "표준편차", "최소", "25%", "중앙값", "75%", "최대"]
            table["관측 월"] = table["관측 월"].astype(int)
            table = table.round(2)
            st.caption("전체 기간의 실제 관측값만 사용합니다. 금액 단위는 미국 달러입니다.")
        st.dataframe(table, hide_index=True, height=268, width="stretch")


def cleaning_ui(names, raw):
    st.subheader("예측에 쓸 자료 정리")
    a,b,c,d = st.columns(4)
    fill = a.selectbox("결측값 채우기", FILL, key="du_fill")
    method = b.selectbox("이상치 기준", [IQR, PCT], key="du_method")
    if method == IQR:
        strength = c.selectbox("IQR 배수", [1.5, 2., 3.], key="du_iqr")
        rule = f"1사분위수와 3사분위수에서 사분위 범위의 {strength:g}배를 벗어난 금액을 표시합니다."
    else:
        strength = c.selectbox("양쪽 경계", [5, 1, 10], format_func=lambda q: f"{q}% ~ {100-q}%",
                               key="du_pct")
        rule = f"하위 {strength}%와 상위 {strength}% 경계 밖의 금액을 표시합니다."
    adjust = d.selectbox("이상치 처리", ["원자료 유지", "경계값으로 조정"], key="du_adjust") != "원자료 유지"
    clean, flags, low, high = preprocess(raw, fill, method, strength, adjust)
    missing = np.isnan(raw)
    st.caption("시장별로 직전 12개월에 실제 관측값이 6개 이상일 때만 검사합니다. "+rule)
    st.caption("결측값은 이전 달까지 관측한 자료로 채웁니다. 조정을 선택하면 조정 후 금액을 사용합니다. "
               "전처리는 모형 입력에만 적용하며 예측 평가는 원자료로 진행합니다.")
    st.write(f"결측값 {missing.sum():,}건 보완　·　이상치 후보 {flags.sum():,}건 발견　·　"
             f"이상치 {flags.sum() if adjust else 0:,}건 조정")
    with st.expander("발견한 값과 전처리 전후 비교"):
        i,j = np.where(missing | flags)
        if len(i):
            table = pd.DataFrame({"월": np.array(f.months)[i], "시장": np.array(names)[j],
                "구분": np.where(missing[i,j], "결측", "이상치 후보"),
                "원자료": raw[i,j], "모형 입력": clean[i,j], "하한": low[i,j], "상한": high[i,j]})
            st.caption("단위는 미국 달러입니다. 실제 수출의 급증·급락일 수도 있으므로 조정 전에 확인하세요.")
            st.dataframe(table.round(2), hide_index=True, width="stretch", height=254)
        else:
            st.caption("현재 기준으로 발견한 결측값과 이상치가 없습니다.")
    frame = pd.DataFrame(clean, index=f.months, columns=names).rename_axis("month")
    st.download_button("전처리 결과 CSV 저장", frame.to_csv().encode("utf-8-sig"),
                       "exports_clean.csv", "text/csv", key="du_save", on_click="ignore")
    return frame


def heatmap(sample):
    corr = sample.corr(min_periods=2)
    data = pd.DataFrame([(x,y,corr.loc[y,x]) for x in corr for y in corr],
                        columns=["가로","세로","계수"])
    data["표시"] = data["계수"].map(lambda x: f"{x:.2f}" if np.isfinite(x) else "–")
    base = alt.Chart(data).encode(
        x=alt.X("가로:N", title=None, sort=list(corr), axis=alt.Axis(labelAngle=-25)),
        y=alt.Y("세로:N", title=None, sort=list(corr)), tooltip=["가로:N","세로:N","표시:N"])
    rect = base.mark_rect().encode(color=alt.Color("계수:Q",
        scale=alt.Scale(domain=[-1,0,1], range=["#285c8a","#f6f4f2","#a42d54"]), legend=None))
    marks = base.mark_text(fontSize=12).encode(
        text="표시:N", color=alt.condition("abs(datum['계수']) > 0.58",
                                       alt.value("white"),alt.value("#2E2031")))
    return (rect+marks).properties(height=max(130,len(corr)*40))


def explore(original, prepared):
    st.subheader("시장과 그래프 선택")
    a,b,c = st.columns([1,1.45,1])
    kind = a.selectbox("그래프", ["시계열","히스토그램","막대","산점도","상자그림","상관 히트맵"],
                       key="du_kind")
    period = b.selectbox("탐색 기간", ["첫 Training Set · 2023-11까지","전체 기간 · 2026-11까지"],
                         key="du_period")
    stage = c.selectbox("표시할 자료", ["원자료","전처리 결과"], key="du_stage")
    frame = original if stage == "원자료" else prepared
    if period.startswith("첫"):
        frame = frame.loc[:"2023-11"]
    names = list(frame)
    # 기존 파일의 선택이 새 시장 목록을 비워 버리지 않도록 선택 상태를 분리한다.
    key = sha256("|".join(names).encode("utf-8")).hexdigest()[:12]
    unit = "백만 달러" if frame.max().max() >= 1e6 else "달러"
    frame = frame / (1e6 if unit == "백만 달러" else 1)
    title = f"수출액 ({unit})"
    red, teal = "#ac335b", "#18736d"
    if kind == "산점도":
        left,right = st.columns(2)
        x = left.selectbox("X축 시장", names, key="du_x_"+key)
        y = right.selectbox("Y축 시장", [m for m in names if m!=x], key=f"du_y_{key}_{names.index(x)}")
        pair = frame[[x,y]].dropna()
        if len(pair) < 2:
            st.info("두 시장에서 함께 관측된 월이 두 개 이상 필요합니다.")
            return
        pair.columns = ["X","Y"]
        chart = alt.Chart(pair.reset_index()).mark_circle(size=68,color=teal,opacity=.7).encode(
            x=alt.X("X:Q", title=f"{x} ({unit})", scale=alt.Scale(zero=False)),
            y=alt.Y("Y:Q", title=f"{y} ({unit})", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("month:N",title="월"),alt.Tooltip("X:Q",title=x,format=",.3f"),
                     alt.Tooltip("Y:Q",title=y,format=",.3f")])
        st.caption(f"한 점은 두 시장에 모두 자료가 있는 한 달입니다. 총 {len(pair)}개월을 비교합니다.")
    elif kind == "히스토그램":
        left,right = st.columns([2,1])
        market = left.selectbox("X축 수출액을 볼 시장", names, key="du_hist_market_"+key)
        bins = right.select_slider("최대 구간 수", [5,10,15,20,30], value=10, key="du_bins")
        values = frame[market].dropna().to_frame("금액")
        chart = alt.Chart(values).mark_bar(color=red).encode(
            x=alt.X("금액:Q",bin=alt.Bin(maxbins=bins),title=title),
            y=alt.Y("count():Q",title="해당 월 수",axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("금액:Q",bin=alt.Bin(maxbins=bins),title=title),
                     alt.Tooltip("count():Q",title="개월 수")])
    else:
        defaults = [m for m in ("미국","중국","일본") if m in names]
        group = st.multiselect("비교할 시장 (최대 8개)", names, default=defaults if len(defaults)>1 else names[:3],
                               max_selections=8, key="du_group_"+key)
        if not group or (kind=="상관 히트맵" and len(group)<2):
            st.info("비교할 시장을 선택하세요. 상관 히트맵은 두 개 이상의 시장이 필요합니다.")
            return
        sample = frame[group]
        if kind == "상관 히트맵":
            st.caption("함께 관측된 월의 피어슨 상관계수입니다. 공통 추세로 높아질 수 있습니다. "
                       "관측 부족이나 변동이 없어 계산할 수 없는 칸은 대시로 표시합니다.")
            st.altair_chart(heatmap(sample), width="stretch", key="du_heatmap")
            return
        long = sample.reset_index().melt("month", var_name="시장", value_name="금액")
        if kind == "시계열":
            chart = alt.Chart(long).mark_line(strokeWidth=2.3,invalid="break-paths-show-domains").encode(
                x=alt.X("month:T",title=None,axis=alt.Axis(format="%Y-%m",tickCount=6)),
                y=alt.Y("금액:Q",title=title), color=alt.Color("시장:N",sort=group),
                tooltip=["시장:N",alt.Tooltip("month:N",title="월"),alt.Tooltip("금액:Q",title=title,format=",.3f")])
        elif kind == "막대":
            options = {"월평균":"mean","합계":"sum","중앙값":"median","최댓값":"max"}
            stat = st.radio("Y축 통계", list(options), horizontal=True, key="du_bar")
            amounts = sample.agg(options[stat])
            table = pd.DataFrame({"시장":group,"금액":amounts.values,"개월 수":sample.count().values})
            chart = alt.Chart(table).mark_bar(color=red,cornerRadiusEnd=5).encode(
                x=alt.X("시장:N",sort="-y",title=None,axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("금액:Q",title=f"{stat} ({unit})"),
                tooltip=["시장:N",alt.Tooltip("금액:Q",title=title,format=",.3f"),"개월 수:Q"])
            if sample.isna().any().any():
                st.caption("결측값은 집계에서 제외합니다. 합계 비교 시 시장별 관측 월 수를 확인하세요.")
        else:
            chart = alt.Chart(long.dropna()).mark_boxplot(extent=1.5,size=35,color=teal).encode(
                x=alt.X("시장:N",title=None,sort=group,axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("금액:Q",title=title))
            st.caption("선택 기간 전체의 중앙값과 분포입니다. 직전 12개월을 쓰는 전처리 기준과 점의 위치가 다를 수 있습니다.")
    st.altair_chart(chart.properties(height=295), width="stretch", key="du_plot")


def render_data():
    st.subheader("월별 수출액 불러오기")
    a,b = st.columns([1.2,1])
    upload = a.file_uploader("내 자료로 분석하기 (선택)", type=["csv","xlsx","xls"],
                             max_upload_size=2, key="du_upload")
    b.caption("파일이 없으면 공개 예시를 사용합니다. 첫 열은 month, 이후 열은 시장별 월 수출액(미 달러)입니다. "
              "2020년 1월부터 2026년 11월까지 2~50개 시장을 입력합니다. 엑셀은 첫 시트만 읽습니다.")
    b.download_button("예시 CSV 받기", (f.ROOT/"exports.csv").read_bytes(),
                      "exports.csv", "text/csv", key="du_example", on_click="ignore")
    try:
        if upload is None:
            names, raw, omitted = list(f.markets), f.sales.copy(), []
            label = "공개 통계 · HS 330499"
        else:
            suffix = Path(upload.name).suffix.lower().lstrip(".")
            names, raw, omitted = load_table(upload.getvalue(), suffix)
            label = f"사용자 {suffix.upper()}"
        if omitted:
            st.warning(f"빠진 월 {len(omitted)}개를 빈 행으로 복원했습니다. " + ", ".join(omitted[:6])
                       + (" 등" if len(omitted)>6 else ""))
        original = pd.DataFrame(raw, index=f.months, columns=names).rename_axis("month")
        a,b,c,d = st.columns(4)
        a.metric("기간 × 시장", f"{len(f.months)}개월 × {len(names)}개")
        b.metric("관측 금액 수", f"{np.isfinite(raw).sum():,}건")
        c.metric("결측 금액 수", f"{np.isnan(raw).sum():,}건")
        d.metric("중복 월", f"{original.index.duplicated().sum()}건")
        st.caption(f"{label} 기준입니다. 달러 기호와 천 단위 쉼표를 정리하고 월순으로 정렬합니다. "
                   "빈칸과 NA는 결측이며 실제 0은 이 모형에서 사용할 수 없습니다.")
        if original.count().min() < len(original)/2:
            st.warning("절반 이상이 결측인 시장이 있습니다. 채운 값이 많아 전망과 오차율을 신중히 해석해야 합니다.")
        preview(original)
        prepared = cleaning_ui(names, raw)
    except DataError as err:
        st.error(f"자료 확인이 필요합니다. {err}")
        st.stop()
    explore(original, prepared)
    return names, raw, prepared.to_numpy(copy=True), label
