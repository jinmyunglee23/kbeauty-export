"""두 가지 목표를 별도로 학습하고 예측 시점마다 확정된 자료만 추가한다."""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import forecast as f

LOG, TREE, NET = CLASSES = ("로지스틱 회귀", "의사결정나무", "신경망 MLP")
CUSTOM = "사용자 릿지"
X_NAMES = ("수출 규모", "직전 3개월 대비", "전년 대비", "최근 월 비중",
           "계절 패턴", "예측 시작월", "타 시장 추세", "원·달러 환율", "변동성", "수출시장")
DESCRIPTIONS = ("최근 3개월 합계 (백만 달러)", "직전 3개월과 비교한 최근 3개월 합계",
                "최근 3개월의 전년 동기 대비 변화", "마지막 달 실적과 최근 3개월 평균의 비율",
                "작년 목표 분기와 그 직전 기준 구간의 차이", "목표 첫 달 (월별 원핫)",
                "다른 시장의 합계가 직전 3개월 대비 변한 정도", "최근 3개월 평균 환율의 직전 3개월 대비 변화",
                "최근 6개월 로그 수출액의 표준편차", "시장별 원핫 또는 정수 코드")
DEFAULTS = X_NAMES[:9]


@dataclass(frozen=True)
class Options:
    value_x: tuple = DEFAULTS
    growth_x: tuple = DEFAULTS
    alpha: int = 30
    growth: int = 0
    split: int = 4
    c: float = 1.0
    depth: int = 4
    hidden: int = 8
    seed: int = 42
    encoding: str = "원핫"


def inputs(t, x, encoding):
    # 앞의 4개와 계절성, 타 시장, 환율은 기존 릿지와 같은 정의를 쓴다.
    v = f.features(t, [f.SEASON, f.OTHERS, f.FX], x)
    cat = np.eye(x.shape[1]) if encoding == "원핫" else np.arange(x.shape[1])[:, None]
    parts = (v[:, 3:4], v[:, :1], v[:, 1:2], v[:, 2:3], v[:, 4:5],
             v[:, 5:17], v[:, 17:18], v[:, 18:19],
             np.log(x[t-5:t+1]).std(axis=0)[:, None], cat)
    return dict(zip(X_NAMES, parts))


def auc(y, score):
    return roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan


def assess(y, score, threshold):
    """실측 기준과 분류 확률 판정선을 구분한다. 행은 실측, 열은 예측이다."""
    pred = score >= threshold
    a, b, c, d = np.bincount(2*y.astype(int) + pred.astype(int), minlength=4)

    def rate(n, total):
        return 100*n/total if total else np.nan

    return {"정확도": rate(a+d, len(y)), "정밀도": rate(d, d+b), "재현율": rate(d, d+c),
            "F1": rate(2*d, 2*d+b+c), "특이도": rate(a, a+b), "Test AUC": auc(y, score),
            "TN": a, "FP": b, "FN": c, "TP": d}


def roc_table(truth, scores):
    rows = []
    if np.unique(truth).size == 2:
        for name, a in scores.items():
            fp, tp, _ = roc_curve(truth, a, drop_intermediate=False)
            rows.extend((name, i, x, y) for i, (x, y) in enumerate(zip(fp, tp)))
    return pd.DataFrame(rows, columns=["모형", "순서", "위양성률", "재현율"])


def train_growth(x, y, target, options):
    # 새 예측 시점마다 훈련 표본으로 평균과 표준편차를 다시 계산한다.
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-9] = 1
    x, target = (x-center)/scale, (target-center)/scale
    models = [LogisticRegression(C=options.c, max_iter=500),
              DecisionTreeClassifier(max_depth=options.depth, min_samples_leaf=12,
                                     random_state=options.seed),
              MLPClassifier(hidden_layer_sizes=(options.hidden,), activation="relu",
                            alpha=0.01, max_iter=450, tol=0.0005, random_state=options.seed)]
    scores, messages = {}, []
    if np.unique(y).size < 2:
        return ({m: np.full(len(target), y.mean()) for m in CLASSES},
                np.zeros(x.shape[1]), ["성장 학습 표본이 한 종류여서 관측 비율을 사용했습니다."])
    for name, clf in zip(CLASSES, models):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(x, y)
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                messages.append(name + "의 학습 반복 한도에 도달했습니다.")
        scores[name] = clf.predict_proba(target)[:, 1]
    return scores, models[1].feature_importances_, messages


def run(raw, x, opt=Options()):
    """한 달의 공표 여유를 두고 각 예측 시점의 수출액과 성장 점수를 구한다."""
    if not opt.value_x or not opt.growth_x:
        raise ValueError("수출액과 성장 모형 각각에서 변수를 하나 이상 선택하세요.")
    origins = f.EVAL_ORIGINS + [f.NOW]
    blocks = {t: inputs(t, x, opt.encoding) for t in range(14, f.NOW+1)}
    groups = [key for key in opt.growth_x for _ in range(blocks[14][key].shape[1])]
    # 학습 목표는 실측값만 사용한다. 보완하거나 상하한을 적용한 값은 X에만 사용한다.
    def design(i, keys):
        return np.column_stack([blocks[i][name] for name in keys])

    by_model = {name: [] for name in [*f.MODELS, CUSTOM]}
    probs = {name: [] for name in CLASSES}
    sizes, notes = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for t in origins:
            # Training Set에는 목표 분기 실적이 예측 기준월까지 확정된 사례만 넣는다.
            past = range(14, t-3)
            actual = np.concatenate([f.actual(i, raw) for i in past])
            ref = np.concatenate([f.recent(i-8, raw) for i in past])
            before = np.concatenate([f.recent(i, x) for i in past])
            va = np.isfinite(actual)
            vg = va & np.isfinite(ref)
            if not vg.any():
                raise ValueError("실제 분기액과 전년 동기액이 모두 관측된 학습 자료가 필요합니다.")
            sizes.append([f.quarter(t), f.months[t], int(va.sum()), int(vg.sum())])
            for m in f.MODELS:
                by_model[m].append(f.predict(t, m, x, raw=raw))
            xv = np.vstack([design(i, opt.value_x) for i in past])[va]
            ratio = f.ridge(xv, np.log(actual[va]/before[va]), design(t, opt.value_x), opt.alpha)
            by_model[CUSTOM].append(f.recent(t, x)*ratio)
            xg = np.vstack([design(i, opt.growth_x) for i in past])[vg]
            target = actual[vg] > ref[vg]*(1 + opt.growth/100)
            scores, importance, warn = train_growth(xg, target, design(t, opt.growth_x), opt)
            for name, score in scores.items():
                probs[name].append(score)
            notes.extend(f.quarter(t) + " · " + msg for msg in warn)
    imp = pd.Series(importance, index=groups).groupby(level=0).sum().sort_values(ascending=False)
    obs = np.vstack([f.actual(t, raw) for t in f.EVAL_ORIGINS])
    prev = np.vstack([f.recent(t-8, raw) for t in origins])
    amounts = {m: np.vstack(v) for m, v in by_model.items()}
    scores = {m: np.vstack(v) for m, v in probs.items()}
    # Validation Set에서 두 모형을 고른 뒤 Test Set에서 성능을 측정한다.
    val = slice(0, opt.split)
    test = slice(opt.split, len(obs))
    reg, geo = {}, {}
    for m, v in amounts.items():
        diff = (v[test]-obs[test])/1e6
        reg[m] = {"Validation WAPE": f.wape(obs[val], v[val]),
                  "Test WAPE": f.wape(obs[test], v[test]),
                  "MAE": np.nanmean(abs(diff)) if np.isfinite(diff).any() else np.nan,
                  "RMSE": np.sqrt(np.nanmean(diff**2)) if np.isfinite(diff).any() else np.nan}
        geo[m] = f.wape(obs[test], v[test], axis=0)
    valid = np.isfinite(obs) & np.isfinite(prev[:-1])
    truth = obs > prev[:-1]*(1+opt.growth/100)
    if not valid[val].any() or not valid[test].any():
        raise ValueError("Validation Set과 Test Set 각각에 전년 동기와 해당 분기의 실적이 모두 있는 시장이 필요합니다.")
    validation_auc = {m: auc(truth[val][valid[val]], s[val][valid[val]]) for m, s in scores.items()}
    winner = min(reg, key=lambda k: reg[k]["Validation WAPE"])
    best = max(validation_auc, key=validation_auc.get)
    if not np.isfinite(validation_auc[best]):
        best = LOG
        notes.append("Validation Set에 한 종류만 있어 AUC로 선정할 수 없습니다. 로지스틱 회귀를 기본값으로 표시합니다.")
    return dict(amounts=amounts, scores=scores, previous=prev, actual=obs, truth=truth, valid=valid,
                reg=pd.DataFrame(reg).T, geo=geo, opts=opt, test=test, validation_auc=validation_auc,
                winner=winner, best=best, notes=notes, importance=100*imp,
                sizes=pd.DataFrame(sizes, columns=["예측 대상", "최종 관측월", "수출액 학습 건수", "분류 학습 건수"]))


def evaluate_growth(res, threshold=0.5):
    ix = res["test"]
    mask = res["valid"][ix]
    truth = res["truth"][ix][mask]
    scores = {name: pred[ix][mask] for name, pred in res["scores"].items()}
    metrics = pd.DataFrame({m: assess(truth, s, threshold) for m, s in scores.items()}).T
    metrics.insert(0, "Validation AUC", pd.Series(res["validation_auc"]))
    metrics[["TN", "FP", "FN", "TP"]] = metrics[["TN", "FP", "FN", "TP"]].astype(int)
    return metrics, roc_table(truth, scores), truth, scores

def outlook(res, names, reg, clf, threshold=0.5):
    amt = res["amounts"][reg][-1]
    prev = res["previous"][-1]
    score = res["scores"][clf][-1]
    limit = res["opts"].growth
    agree = np.where((amt > prev*(1+limit/100)) == (score >= threshold), "일치", "엇갈림")
    return pd.DataFrame({"시장": names, "예측액": amt/1e6, "전년 동기": prev/1e6,
                         "증가액": (amt-prev)/1e6, "증가율": 100*(amt/prev-1),
                         "성장 점수": 100*score, "분류 판정": np.where(score >= threshold, "기준 초과", "기준 이하"),
                         "두 분석": np.where(np.isfinite(prev), agree, "비교 불가"),
                         "과거 오차율": res["geo"][reg]})


def cases(res, names, classifier, threshold):
    ix = res["test"]
    mask = res["valid"][ix]
    target = res["truth"][ix][mask]
    score = res["scores"][classifier][ix][mask]
    code = np.array(["TN", "FP", "FN", "TP"])[2*target.astype(int)+(score >= threshold)]
    t, j = np.nonzero(mask)
    growth = 100*(res["actual"][ix][mask]/res["previous"][ix][mask]-1)
    return pd.DataFrame({"분기": [f.quarter(f.EVAL_ORIGINS[i+ix.start]) for i in t],
                         "시장": np.asarray(names)[j], "실제 증감률 (%)": growth,
                         "성장 점수 (%)": 100*score, "실제 기준 초과": target.astype(int),
                         "예측 기준 초과": (score >= threshold).astype(int), "판정": code})


def history(res, names):
    rows = []
    for k, t in enumerate(f.EVAL_ORIGINS):
        group = "Validation Set" if k < res["opts"].split else "Test Set"
        for j, name in enumerate(names):
            vals = [a[k, j] for a in res["amounts"].values()]
            rows.append([group, f.quarter(t), f.months[t], name, res["actual"][k, j], *vals])
    return pd.DataFrame(rows, columns=["구간", "예측 분기", "최종 관측월", "시장", "실제 수출액(USD)", *res["amounts"]])


def export_default(folder):
    """출력 표는 웹앱과 동일한 함수와 기본 설정으로 재생성한다."""
    folder.mkdir(parents=True, exist_ok=True)
    result = run(f.sales, f.sales)
    reg, clf = result["winner"], result["best"]
    metrics, roc, _, _ = evaluate_growth(result)
    view = outlook(result, f.markets, reg, clf).sort_values("예측액", ascending=False)
    view = view.rename(columns={n: n+" (백만 USD)" for n in ["예측액", "전년 동기", "증가액"]})
    cm = metrics.loc[clf, ["TN", "FP", "FN", "TP"]].to_numpy().astype(int).reshape(2, 2)
    table = pd.DataFrame(cm, columns=["예측 비증가", "예측 증가"], index=["실제 비증가", "실제 증가"])
    outputs = {"2027년_1분기_수출전망": view, "분기별_검증": history(result, f.markets),
               "시장별_분류결과": cases(result, f.markets, clf, 0.5), "ROC": roc,
               "증가여부_혼동행렬": table.rename_axis("실제와 예측").reset_index(),
               "분류모형_비교": metrics.rename_axis("모형").reset_index(),
               "수출액모형_비교": result["reg"].rename_axis("모형").reset_index(),
               "나무_변수중요도": result["importance"].rename("중요도 (%)").rename_axis("변수").reset_index()}
    for name, data in outputs.items():
        data.round(6).to_csv(folder/(name+".csv"), index=False, encoding="utf-8-sig")
    print(reg, clf)
    print(metrics.round(4).to_string())


if __name__ == "__main__":
    export_default(f.ROOT/"분석결과")
