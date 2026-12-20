"""기초·미용 화장품류(HS 330499) 수출액의 3개월 합계 예측과 시점별 검증."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig") as handle:
        return list(csv.reader(handle))


# 2. 중복 월, 결측값, 금액 단위를 별도로 점검한 원자료를 읽는다.
header, *rows = read_csv("exports.csv")
markets = header[1:]
months = [row[0] for row in rows]
sales = np.array([row[1:] for row in rows], dtype=float)
rates = dict(read_csv("fx.csv")[1:])
fx = np.array([rates[m] for m in months], dtype=float)
assert months == [f"{2020 + n // 12}-{n % 12 + 1:02}" for n in range(83)]
assert sales.shape == (83, 18) and (sales > 0).all() and (fx > 0).all()

BASE, SAME, TREND, SEASON, OTHERS, FX = (
    "최근 3개월", "작년 같은 분기", "수출 흐름", "계절성 추가", "타 시장 흐름 추가", "환율 추가")
SMOOTH = "시장별 계절추세"
MODELS = [BASE, SAME, TREND, SEASON, OTHERS, FX, SMOOTH]
# 4. Training Set은 매 분기 확장한다. 기본 설정은 Validation Set 4분기, Test Set 7분기다.
EVAL_ORIGINS = list(range(46, 77, 3))  # 두 평가 구간의 예측 기준월. 2027년 전망은 별도다.
NOW = len(months) - 1


def quarter(t):
    # t월까지의 실적이 t+1월에 발표되면, t+2월부터 3개월을 예측한다.
    month = t + 2
    return f"{2020 + month//12}년 {1+(month%12)//3}분기"


def recent(t, sales=sales):
    return sales[t-2:t+1].sum(axis=0)


def actual(t, sales=sales):
    if t + 4 >= len(sales):
        raise ValueError("예측 대상 분기가 끝나지 않았습니다.")
    return sales[t+2:t+5].sum(axis=0)


# 5. 월별 실적에서 예측 시점에 사용할 수 있는 변수만 만든다.
def features(t, groups, sales):
    # 기준월까지 관측된 정보만 사용한다. 한 행은 한 시장이다.
    v = recent(t, sales)
    prev = recent(t-3, sales)
    year = recent(t-12, sales)
    cols = [np.log(v / prev), np.log(v / year),
            np.log(sales[t] / (v/3)), np.log(v / 1e6)]
    if SEASON in groups:
        # 11월 기준이면 올해 1~3월과 작년 9~11월 간의 차이로 계절성을 파악한다.
        cols.append(np.log(recent(t-8, sales) / year))
        cols.extend(np.full(sales.shape[1], int((t+2) % 12 == m)) for m in range(12))
    if OTHERS in groups:
        cols.append(np.log((v.sum()-v) / (prev.sum()-prev)))
    if FX in groups:
        cols.append(np.full(sales.shape[1], np.log(fx[t-2:t+1].mean()/fx[t-5:t-2].mean())))
    return np.column_stack(cols)


# 6. 계절추세 모형과 릿지 회귀를 두 가지 단순 기준과 비교한다.
def predict_seasonal(sales, t):
    """t월까지만 사용하여 t+2, t+3, t+4의 시장별 합계를 추정한다."""
    x = sales[:t+1]
    # 연 중심점을 가운데 두는 2 × 12개월 중심이동평균.
    windows = np.lib.stride_tricks.sliding_window_view(x, 12, axis=0).mean(-1)
    centered = (windows[:-1] + windows[1:]) / 2
    residual = np.log(x[6:-6] / centered)
    # 첫 관측월이 1월이므로 residual의 첫 행은 7월이다.
    log_index = np.array([residual[(m-6)%12::12].mean(0) for m in range(12)])
    index = np.exp(0.5 * (log_index - log_index.mean(0)))
    deseason = x / index[np.arange(len(x)) % 12]

    def level(n, damping):
        base = deseason[-n:].mean(0)
        old = deseason[-n-12:-12].mean(0)
        growth = np.clip(base / old, 0.5, 2)
        # n개월 창 중앙에서 예측 분기 중앙인 t+3까지의 간격을 연수로 환산.
        return base * growth ** (damping * ((n-1)/2 + 3) / 12)

    estimate = 0.60 * level(9, 0.75) + 0.40 * level(4, 0.25)
    return estimate * index[np.arange(t+2, t+5) % 12].sum(0)


def predict(t, model, sales=sales, penalty=30, raw=None):
    if model == SMOOTH:
        return predict_seasonal(sales, t)
    if model == BASE:
        return recent(t, sales)
    if model == SAME:
        return recent(t-8, sales)
    if isinstance(model, tuple):
        groups = model
    else:
        groups = MODELS[3:MODELS.index(model)+1]
    # 과거에서 예측 대상 3개월이 모두 확정된 표본만 학습에 넣는다.
    train = range(14, t-3)
    x = np.vstack([features(i, groups, sales) for i in train])
    source = sales if raw is None else raw
    y = np.concatenate([np.log(actual(i, source)/recent(i, sales)) for i in train])
    keep = np.isfinite(y)
    return recent(t, sales) * ridge(x[keep], y[keep], features(t, groups, sales), penalty)


def ridge(x, y, target, penalty):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1
    x = (x - center) / scale
    # 릿지 회귀. 기본 벌점은 30이며 훈련 구간 안에서만 표준화한다.
    b = np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1]), x.T @ (y-y.mean()))
    log_change = y.mean() + ((target-center)/scale) @ b
    return np.exp(np.clip(log_change, -25, 25))


def wape(y, pred, axis=None):
    # 7. 원래 누락된 목표 실적은 평가에서 제외한다.
    num = 100 * np.nansum(abs(pred-y), axis=axis)
    denom = np.nansum(y, axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / denom
