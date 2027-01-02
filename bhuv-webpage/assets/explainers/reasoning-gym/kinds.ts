// The three kinds of reasoning: their names and colours, the worked examples and the comparison table.

export type Part = "rule" | "case" | "result";
export const kindNames = ["deduction", "induction", "abduction"] as const;
export type Kind = (typeof kindNames)[number];

export const partNames: Readonly<Record<Part, string>> = {
  rule: "Rule",
  case: "Case",
  result: "Result",
};

export interface KindDetails {
  name: string;
  colour: "blue" | "red" | "orange";
  /** Gives words the same colour. Defined in piece.css. */
  className: "cd" | "ci" | "ca";
  given: readonly [Part, Part];
  inferred: Part;
  summary: string;
  trust: string;
}

export const kinds: Readonly<Record<Kind, KindDetails>> = {
  deduction: {
    name: "Deduction",
    colour: "blue",
    className: "cd",
    given: ["rule", "case"],
    inferred: "result",
    summary: "Rule and case, therefore result.",
    trust:
      "If both premises are true, the conclusion has to be. It adds nothing they didn't already contain, though it can still surprise you.",
  },
  induction: {
    name: "Induction",
    colour: "red",
    className: "ci",
    given: ["case", "result"],
    inferred: "rule",
    summary: "Case and result, seen many times, therefore rule.",
    trust:
      "The conclusion goes beyond what was seen, so the next observation can overturn it.",
  },
  abduction: {
    name: "Abduction",
    colour: "orange",
    className: "ca",
    given: ["rule", "result"],
    inferred: "case",
    summary: "Rule and result, therefore case.",
    trust:
      "The case would explain the result, which makes it worth testing. It isn't proved.",
  },
};

export interface Example {
  /** In data-example on its button in piece.html. */
  id: string;
  parts: Readonly<Record<Part, string>>;
  /** What to say about this example in each kind of reasoning. */
  notes: Readonly<Record<Kind, string>>;
}

export const beans: Example = {
  id: "beans",
  parts: {
    rule: "All the beans from this bag are white.",
    case: "These beans are from this bag.",
    result: "These beans are white.",
  },
  notes: {
    deduction: "",
    induction: "The next handful may hold a black bean.",
    abduction: "White beans can come from other bags.",
  },
};

export const examples: readonly Example[] = [
  beans,
  {
    id: "load-balancer",
    parts: {
      rule: "Every request through the old load balancer times out.",
      case: "These requests went through the old load balancer.",
      result: "These requests timed out.",
    },
    notes: {
      deduction: "",
      induction: "The next request may get through.",
      abduction: "Requests time out for other reasons too.",
    },
  },
  {
    id: "swans",
    parts: {
      rule: "All swans are white.",
      case: "These birds are swans.",
      result: "These birds are white.",
    },
    notes: {
      deduction:
        "Here the rule is false, so the form is fine and the conclusion can still be wrong.",
      induction:
        "Europeans believed this one until they met black swans in Australia.",
      abduction: "Plenty of white birds aren't swans, so this is a weak guess.",
    },
  },
];

export interface ComparisonRow extends Readonly<Record<Kind, string>> {
  heading: string;
}

export const comparison: readonly ComparisonRow[] = [
  {
    heading: "It asks",
    deduction: "What must be true?",
    induction: "What is probably true in general?",
    abduction: "What would best explain this?",
  },
  {
    heading: "Goes from",
    deduction: "A rule and a case to a result",
    induction: "Many cases and results to a rule",
    abduction: "A rule and a result to a case",
  },
  {
    heading: "How sure",
    deduction: "Certain, if the premises are true and the form is valid",
    induction: "Probable, and more so with a bigger, fairer sample",
    abduction: "Plausible, and only as good as the rivals you considered",
  },
  {
    heading: "Goes beyond the premises",
    deduction: "No, it unpacks them",
    induction: "Yes, past the data",
    abduction: "Yes, to a possible cause",
  },
  {
    heading: "New evidence can overturn it",
    deduction: "No. Adding premises never breaks a valid argument",
    induction: "Yes",
    abduction: "Yes",
  },
  {
    heading: "Check first",
    deduction: "The form, then the content",
    induction: "How the sample was chosen",
    abduction: "Which rivals fit as well",
  },
  {
    heading: "For example",
    deduction: '"Admins need 2FA. Priya is an admin, so Priya needs 2FA."',
    induction: '"Fifty Friday deploys went fine, so Friday deploys are safe."',
    abduction: '"Latency spiked right after the deploy, so the deploy did it."',
  },
];
