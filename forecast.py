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
# 4. 앞선 월을 학습에, 2024년을 판별에, 이후 7분기를 재평가에 쓴다.
TEST = list(range(46, 77, 3))  # 2023년 11월 실적부터 시작해 2024년 1분기 이후를 검증한다.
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


def predict(t, model, sales=sales, penalty=30):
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
    y = np.concatenate([np.log(actual(i, sales)/recent(i, sales)) for i in train])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1
    x = (x - center) / scale
    # 릿지 회귀. 기본 벌점은 30이며 훈련 구간 안에서만 표준화한다.
    b = np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1]), x.T @ (y-y.mean()))
    log_change = y.mean() + ((features(t, groups, sales)-center)/scale) @ b
    return recent(t, sales) * np.exp(log_change)


# 7. 분기마다 그때의 마지막 확정월에 맞춰 모형을 다시 학습한다.
def evaluate(sales=sales):
    observed = np.vstack([actual(t, sales) for t in TEST])
    predictions = {m: np.vstack([predict(t, m, sales) for t in TEST]) for m in MODELS}
    return observed, predictions


def wape(y, pred, axis=None):
    return 100 * np.abs(pred-y).sum(axis=axis) / y.sum(axis=axis)


def choose(y, preds):
    # 2024년 네 분기로 모형 선택. 2025년 이후 일곱 분기는 과거 성능 재평가에 사용한다.
    return min(MODELS, key=lambda m: wape(y[:4], preds[m][:4]))


def confusion(y, pred, last, cutoff=0):
    """행은 실제, 열은 예측. 전년 같은 분기 대비 기준 초과를 양성으로 정의한다."""
    limit = last * (1 + cutoff / 100)
    truth, decision = y > limit, pred > limit
    tn, fp, fn, tp = np.bincount((2*truth + decision).ravel(), minlength=4)

    def pct(value, total):
        return 100 * value / total if total else np.nan

    metrics = {"정확도": pct(tp+tn, truth.size), "정밀도": pct(tp, tp+fp),
               "재현율": pct(tp, tp+fn), "F1": pct(2*tp, 2*tp+fp+fn),
               "특이도": pct(tn, tn+fp)}
    return np.array([[tn, fp], [fn, tp]]), metrics, truth, decision


if __name__ == "__main__":
    y, pred = evaluate()
    selected = choose(y, pred)
    print("선택", selected, "과거 검증", [quarter(t) for t in TEST])
    for model in MODELS:
        print(model, "2024 / 2025~ / 전체", *(round(float(wape(y[k], pred[model][k])), 2)
              for k in (slice(0,4), slice(4,None), slice(None))))
    estimates = predict(NOW, selected)
    old = predict(NOW, SAME)
    errors = wape(y[4:], pred[selected][4:], axis=0)
    cm, indicators, truth, decision = confusion(y[4:], pred[selected][4:], pred[SAME][4:])
    print("실제 행 × 예측 열", cm, indicators)
    with (ROOT / "증가여부_혼동행렬.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["실제 / 예측", "비증가", "증가"])
        w.writerow(["비증가", *cm[0]])
        w.writerow(["증가", *cm[1]])
    with (ROOT / "시장별_분류결과.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["분기", "시장", "전년 동기(USD)", "실제(USD)", "예측(USD)", "실제 증가", "예측 증가", "판정"])
        for k, t in enumerate(TEST[4:]):
            for j, name in enumerate(markets):
                a, b = int(truth[k,j]), int(decision[k,j])
                w.writerow([quarter(t), name, round(pred[SAME][k+4,j]), round(y[k+4,j]),
                            round(pred[selected][k+4,j]), a, b, ("TN","FP","FN","TP")[2*a+b]])
    with (ROOT / "2027년_1분기_수출전망.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["수출 대상 시장","2026년 1분기(USD)","2027년 1분기 예측(USD)","전년 동기 대비 예측(%)","평가 WAPE(%)","선택 모형"])
        for i in np.argsort(-estimates):
            row = [markets[i], round(old[i]), round(estimates[i]), round(float(100*(estimates[i]/old[i]-1)),1),
                   round(float(errors[i]),1), selected]
            print(row)
            w.writerow(row)
    with (ROOT / "분기별_검증.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["예측 분기", "최종 관측월", "시장", "실제 수출액(USD)", *MODELS])
        for k, t in enumerate(TEST):
            for i, market in enumerate(markets):
                w.writerow([quarter(t), months[t], market, round(y[k,i]), *[round(pred[m][k,i]) for m in MODELS]])
