"use strict";

function verifyRewriteChain(task, input, reversed = false) {
  const expressions = input.split("\n")
    .map(line => line.replace(/[ \t\r]/g, ""))
    .filter(Boolean);
  if (!expressions.length) return { status: "empty" };

  const start = reversed ? task.goal : task.start;
  const goal = reversed ? task.start : task.goal;
  if (expressions[0] !== start || expressions.at(-1) !== goal) {
    return { status: "endpoints" };
  }

  const steps = [];
  for (let index = 1; index < expressions.length; index += 1) {
    const target = expressions[index];
    const edges = task.graph[expressions[index - 1]];
    if (!Object.hasOwn(edges, target)) {
      return { status: "step", transition: index, steps };
    }
    steps.push({ target, rule: edges[target] });
  }
  return { status: "valid", length: steps.length, excess: steps.length - task.minimum, steps };
}

if (typeof document !== "undefined") {
  const task = globalThis.REWRITE_CASE;
  const input = document.querySelector("#chain");
  const panel = document.querySelector("#result");
  const feedback = document.querySelector("#feedback");
  const trace = document.querySelector("#trace");
  const length = document.querySelector("#length");
  const lengthUnit = document.querySelector("#length-unit");
  const englishSteps = n => n === 1 ? "step" : "steps";
  const russianPlural = new Intl.PluralRules("ru");
  const russianStepForms = { one: "шаг", few: "шага", many: "шагов", other: "шага" };
  const russianSteps = n => russianStepForms[russianPlural.select(n)];
  const translations = {
    en: {
      steps: englishSteps,
      rules: {
        assoc_left: "Regroup addition",
        assoc_right: "Regroup addition",
        distribute: "Distribute multiplication",
        factor: "Factor a common term",
      },
      shortest: ["Shortest chain", "Every rewrite is legal and the chain matches the exact minimum."],
      longer: n => ["Valid chain", "This chain uses " + n + " extra " + englishSteps(n) + " above the exact minimum."],
      empty: ["Enter a chain", "Add the start, any intermediate expressions, and the target."],
      endpoints: ["Endpoints do not match", "Use the start and target shown above in the selected direction."],
      invalidStep: n => ["Step " + n + " is invalid", "That transition cannot be made with one legal rewrite. Check the operation and parentheses."],
      edited: ["Chain edited", "Select Check chain to update the result."],
    },
    ru: {
      steps: russianSteps,
      rules: {
        assoc_left: "Перегруппировка слагаемых",
        assoc_right: "Перегруппировка слагаемых",
        distribute: "Раскрытие скобок",
        factor: "Вынесение общего множителя",
      },
      shortest: ["Кратчайшая цепочка", "Все шаги допустимы. Длина цепочки равна точному минимуму."],
      longer: n => ["Корректная цепочка", "В цепочке на " + n + " " + russianSteps(n) + " больше, чем в кратчайшей."],
      empty: ["Введите цепочку", "Добавьте начальное, промежуточные и целевое выражения."],
      endpoints: ["Проверьте начало и конец", "Первое и последнее выражения должны соответствовать выбранному направлению."],
      invalidStep: n => ["Шаг " + n + " недопустим", "За один шаг можно применить только одно разрешённое преобразование. Проверьте операцию и скобки."],
      edited: ["Цепочка изменена", "Нажмите «Проверить цепочку», чтобы обновить результат."],
    },
  };
  const copy = translations[document.documentElement.lang] ?? translations.en;
  let reversed = false;

  function showEndpoints() {
    document.querySelector("#start").textContent = reversed ? task.goal : task.start;
    document.querySelector("#goal").textContent = reversed ? task.start : task.goal;
  }

  function showFeedback(state, title, detail) {
    panel.dataset.state = state;
    const heading = document.createElement("strong");
    heading.textContent = title;
    const explanation = document.createElement("p");
    explanation.id = "result-detail";
    explanation.textContent = detail;
    feedback.replaceChildren(heading, explanation);
    if (state === "invalid") {
      input.setAttribute("aria-invalid", "true");
      input.setAttribute("aria-describedby", "chain-help result-detail");
    } else {
      input.removeAttribute("aria-invalid");
      input.setAttribute("aria-describedby", "chain-help");
    }
  }

  function showTrace(steps) {
    trace.replaceChildren();
    for (const step of steps) {
      const item = document.createElement("li");
      const expression = document.createElement("code");
      expression.textContent = step.target;
      item.append(copy.rules[step.rule], expression);
      trace.append(item);
    }
    trace.hidden = !steps.length;
  }

  function runCheck(focusOnError = false) {
    const verdict = verifyRewriteChain(task, input.value, reversed);
    length.textContent = verdict.status === "valid" ? String(verdict.length) : "–";
    lengthUnit.textContent = copy.steps(verdict.length ?? 0);
    showTrace(verdict.steps ?? []);
    switch (verdict.status) {
      case "valid":
        showFeedback("valid", ...(verdict.excess === 0 ? copy.shortest : copy.longer(verdict.excess)));
        break;
      case "empty":
        showFeedback("invalid", ...copy.empty);
        break;
      case "endpoints":
        showFeedback("invalid", ...copy.endpoints);
        break;
      case "step":
        showFeedback("invalid", ...copy.invalidStep(verdict.transition));
        break;
    }
    if (focusOnError && verdict.status !== "valid") input.focus();
  }

  function loadExample(name) {
    const example = task.examples[name];
    input.value = (reversed ? example.slice().reverse() : example).join("\n");
    runCheck();
  }

  document.querySelector("#task-id").textContent = task.id;
  document.querySelector("#minimum").textContent = task.minimum;
  document.querySelector("#minimum-unit").textContent = copy.steps(task.minimum);
  document.querySelector("#checker").addEventListener("submit", event => {
    event.preventDefault();
    runCheck(true);
  });
  for (const button of document.querySelectorAll("[data-example]")) {
    button.addEventListener("click", () => loadExample(button.dataset.example));
  }
  document.querySelector("#reverse").addEventListener("click", () => {
    reversed = !reversed;
    input.value = input.value.split("\n").reverse().join("\n");
    showEndpoints();
    runCheck();
  });
  input.addEventListener("input", () => {
    if (panel.dataset.state === "pending") return;
    length.textContent = "–";
    lengthUnit.textContent = copy.steps(0);
    showTrace([]);
    showFeedback("pending", ...copy.edited);
  });

  showEndpoints();
  loadExample("shortest");
}
