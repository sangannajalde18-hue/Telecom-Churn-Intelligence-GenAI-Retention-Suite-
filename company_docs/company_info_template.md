# ChurnGuard AI — Company Knowledge Base

> **TEMPLATE WITH SAMPLE DATA.** Plan names, prices, discounts and rules below are illustrative
> placeholders. Prices are calibrated to the MonthlyCharges ranges in `telecom_churn_data_vois.csv`.
> Replace everything with approved company data before any recommendation reaches a customer.
> Keep the headings, field names and Driver Tags unchanged so chunking and retrieval keep working.

---

## 0. Document Control

- Document owner: [Name / Department]
- Version: 1.0
- Effective date: [YYYY-MM-DD]
- Next review date: [YYYY-MM-DD]
- Currency: sample prices shown as $ (replace with your billing currency)
- Rule: remove expired offers and superseded versions so the RAG index only holds current content.

---

## 1. Company Overview

- Company name: [Telecom Company Name]
- Services: phone service (single and multiple lines), home internet (DSL and Fiber optic), value-added services (security, backup, device protection, tech support), streaming (TV and movies)
- Customer care: [Phone number] (24x7), app chat, email [support@company.com]
- Retention desk hours: [Mon–Sat, 9:00–20:00]

---

## 2. Model Feature Reference

The churn model is trained on the following customer attributes. SHAP output uses these names.
Each customer is described by exactly these fields.

| Feature | Possible values | Meaning |
|---|---|---|
| gender | Male, Female | Not used for any offer decision (see Section 6.4) |
| SeniorCitizen | 0, 1 | 1 = senior citizen |
| Partner | Yes, No | Customer has a partner on record |
| Dependents | Yes, No | Customer has dependents on record |
| tenure | 0–72 | Months with the company |
| PhoneService | Yes, No | Has phone service |
| MultipleLines | Yes, No, No phone service | More than one phone line |
| InternetService | DSL, Fiber optic, No | Type of home internet |
| OnlineSecurity | Yes, No, No internet service | Has Online Security Pack |
| OnlineBackup | Yes, No, No internet service | Has Cloud Backup |
| DeviceProtection | Yes, No, No internet service | Has Device Protection |
| TechSupport | Yes, No, No internet service | Has Premium Tech Support |
| StreamingTV | Yes, No, No internet service | Has Streaming TV |
| StreamingMovies | Yes, No, No internet service | Has Streaming Movies |
| Contract | Month-to-month, One year, Two year | Contract term |
| PaperlessBilling | Yes, No | Receives e-bills instead of paper bills |
| PaymentMethod | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | How the customer pays |
| MonthlyCharges | about 18 to 119 | Current monthly bill |
| TotalCharges | 0 and above | Lifetime billed amount (blank for tenure 0, treat as new customer) |

**One-hot naming:** if the model was trained with `get_dummies`, SHAP features appear as
`Contract_Month-to-month`, `InternetService_Fiber optic`, `PaymentMethod_Electronic check`,
`TechSupport_No`, and so on. Section 4 uses the `Feature = Value` form; map them in code.

---

## 3. Plans and Services

### 3.1 Phone Plans

| Plan ID | Name | Monthly Price | Details |
|---|---|---|---|
| PH-1 | Phone Single Line | 20 | One line, unlimited talk and text |
| PH-2 | Phone Multi Line | 30 | Two or more lines, unlimited talk and text |

### 3.2 Internet Plans

| Plan ID | Name | Monthly Price | Details |
|---|---|---|---|
| NET-DSL | DSL Internet | 40 | Standard broadband, up to 50 Mbps |
| NET-FIB | Fiber Optic Internet | 70 | High-speed fibre, up to 500 Mbps |

Typical bundles: Phone + DSL is about 60. Phone + Fiber is about 90. Add-ons are charged on top.

### 3.3 Add-ons (require an internet plan)

| Add-on ID | Feature column | Name | Monthly Price | Description |
|---|---|---|---|---|
| ADD-SEC | OnlineSecurity | Online Security Pack | 5 | Anti-virus, safe browsing, spam filter |
| ADD-BKP | OnlineBackup | Cloud Backup | 5 | 100 GB cloud storage |
| ADD-DEV | DeviceProtection | Device Protection | 5 | Damage and theft cover for one device |
| ADD-TSP | TechSupport | Premium Tech Support | 10 | Priority helpline and remote diagnosis |
| ADD-STV | StreamingTV | Streaming TV | 10 | [TV package details] |
| ADD-SMV | StreamingMovies | Streaming Movies | 10 | [Movie library details] |

### 3.4 Contracts

| Contract | Rule |
|---|---|
| Month-to-month | No lock-in, no early termination fee, standard pricing |
| One year | 12-month commitment, [X]% off the monthly price, early termination fee applies |
| Two year | 24-month commitment, [Y]% off the monthly price, early termination fee applies |

### 3.5 Payment and Billing Options

| PaymentMethod | Notes |
|---|---|
| Bank transfer (automatic) | Auto-debit, eligible for auto-pay credit |
| Credit card (automatic) | Auto-charge, eligible for auto-pay credit |
| Electronic check | Manual payment each cycle, no auto-pay credit |
| Mailed check | Manual payment by post, allow 5 extra days for delivery |

PaperlessBilling: e-bills sent by email and app with payment reminders 5 days before due date.

---

## 4. Churn Driver Playbook (SHAP Feature to Solution Mapping)

Only use features whose SHAP value **pushes toward churn** for this customer. A feature that
lowers churn risk must not trigger an offer. Use the top 3 churn-increasing features.

| Driver Tag | Trigger condition | Problem description | Solution IDs |
|---|---|---|---|
| CONTRACT_MTM | Contract = Month-to-month | No lock-in, easy to leave | OFF-CONTRACT-01 |
| ECHECK_PAYMENT | PaymentMethod = Electronic check | Manual payments, missed or failed payments, billing friction | OFF-PAYMENT-02 |
| FIBER_PRICE | InternetService = Fiber optic, MonthlyCharges high | Pays premium price for fibre, perceives low value | OFF-FIBER-03 |
| HIGH_BILL | MonthlyCharges above 70 | Bill feels too high | OFF-LOYAL-08, OFF-FIBER-03 |
| NO_SECURITY | OnlineSecurity = No (with internet) | Lacks protection, lower engagement | OFF-SECURITY-04 |
| NO_TECHSUPPORT | TechSupport = No (with internet) | No help when problems occur | OFF-TECHSUPPORT-05 |
| NO_BACKUP_DEVICE | OnlineBackup = No or DeviceProtection = No (with internet) | Low service stickiness | OFF-PROTECT-06 |
| LOW_TENURE | tenure at most 12 | New customer, highest early-life churn | OFF-ONBOARD-07 |
| LOW_TOTAL | TotalCharges low (follows low tenure) | Same population as LOW_TENURE | OFF-ONBOARD-07 |
| SINGLE_HOUSEHOLD | Partner = No and Dependents = No | Single-line, single-person household | OFF-HOUSEHOLD-09 |
| SENIOR | SeniorCitizen = 1 | Needs simple plans and accessible support | OFF-SENIOR-10 |
| PAPERLESS_BILLING | PaperlessBilling = Yes | Bill not noticed or unclear | OFF-BILLCLARITY-11 |
| NO_STREAMING | StreamingTV = No or StreamingMovies = No (with internet) | Low entertainment value from the plan | OFF-STREAM-12 |
| MULTILINE | MultipleLines = Yes and high MonthlyCharges | Pays for several lines | OFF-LOYAL-08 |
| NO_INTERNET | InternetService = No | Phone-only customer | OFF-CROSSSELL-13 |
| GENERIC | No specific driver matches | Fallback | OFF-GENERAL-00 |

### 4.1 Internal Analytical Reference (from the training data, not for customer use)

Churn rate in the training data is about 26.5% overall. Highest-risk segments:

| Segment | Churn rate |
|---|---|
| Month-to-month contract | 43% (vs 11% one-year, 3% two-year) |
| Electronic check payment | 45% (vs 15–19% for other methods) |
| Fiber optic internet | 42% (vs 19% DSL, 7% no internet) |
| No Online Security | 42% (vs 15% with it) |
| No Tech Support | 42% (vs 15% with it) |
| No Online Backup / No Device Protection | 40% / 39% |
| Tenure 6 months or less | 53% (vs 10% for tenure over 48 months) |
| Senior citizens | 42% (vs 24% non-seniors) |
| Partner = No / Dependents = No | 33% / 31% (vs 20% / 16%) |
| PaperlessBilling = Yes | 34% (vs 16%) |

Use these to prioritise which offer to lead with when several drivers apply. Never quote them to customers.

---

## 5. Retention Offers

Each offer is one self-contained section so it can be retrieved as a single chunk.

### OFF-CONTRACT-01 — Contract Commitment Incentive

- **Addresses drivers:** CONTRACT_MTM
- **Benefit:** Move to a One year contract and get 2 months of monthly charges as bill credit, plus one free add-on for 3 months (ADD-SEC or ADD-TSP). Move to a Two year contract and get 3 months credit plus one free add-on for 6 months.
- **Eligible customers:** Contract = Month-to-month
- **Not eligible:** Customers with unpaid dues
- **Validity:** [Start date] to [End date]
- **Approval:** Agent
- **Agent script:** "If you choose a 12-month plan, we'll credit two months of charges and add a free protection feature."

### OFF-PAYMENT-02 — Auto-Pay Switch Incentive

- **Addresses drivers:** ECHECK_PAYMENT
- **Benefit:** 5 credit per month for 6 months when switching PaymentMethod to Bank transfer (automatic) or Credit card (automatic). 5-day grace on the due date for the first 3 cycles.
- **Eligible customers:** PaymentMethod = Electronic check or Mailed check
- **Approval:** Agent
- **Agent script:** "Set up auto-pay once and you'll never miss a due date, and we'll credit your bill for 6 months."

### OFF-FIBER-03 — Fiber Value Programme

- **Addresses drivers:** FIBER_PRICE, HIGH_BILL
- **Benefit:** Option A: price lock on Fiber optic for 12 months plus free speed and router check. Option B: 10% off monthly bill for 3 months. Option C: switch to DSL Internet (NET-DSL) and save about 30 per month if the customer does not need fibre speeds.
- **Eligible customers:** InternetService = Fiber optic
- **Not eligible for Option B:** Customers already on a discount
- **Approval:** Agent
- **Agent script:** "We can lock your fibre price for a year and check your connection quality, or find a plan that fits your needs better."

### OFF-SECURITY-04 — Online Security Trial

- **Addresses drivers:** NO_SECURITY
- **Benefit:** ADD-SEC free for 3 months, then 5 per month unless cancelled
- **Eligible customers:** InternetService is DSL or Fiber optic and OnlineSecurity = No
- **Approval:** Agent
- **Note:** Disclose the post-trial charge and obtain explicit consent.

### OFF-TECHSUPPORT-05 — Premium Tech Support Trial

- **Addresses drivers:** NO_TECHSUPPORT
- **Benefit:** ADD-TSP free for 3 months, plus one proactive wellness call in month 1. Then 10 per month unless cancelled.
- **Eligible customers:** InternetService is DSL or Fiber optic and TechSupport = No
- **Approval:** Agent
- **Note:** Disclose the post-trial charge and obtain explicit consent.

### OFF-PROTECT-06 — Protection Bundle

- **Addresses drivers:** NO_BACKUP_DEVICE, NO_SECURITY
- **Benefit:** ADD-SEC + ADD-BKP + ADD-DEV together at 5 total for 6 months (normally 15)
- **Eligible customers:** InternetService is DSL or Fiber optic and at least two of OnlineSecurity, OnlineBackup, DeviceProtection are No
- **Approval:** Agent

### OFF-ONBOARD-07 — New Customer Care Programme

- **Addresses drivers:** LOW_TENURE, LOW_TOTAL
- **Benefit:** Welcome call within 7 days, free speed or line quality check, ADD-SEC free for 2 months (if internet customer), one-time 10 credit on next bill
- **Eligible customers:** tenure at most 12 (tenure 0 is a customer in first month)
- **Approval:** Automatic
- **Agent script:** "As a new customer, we want to be sure everything works well for you."

### OFF-LOYAL-08 — Loyalty Discount

- **Addresses drivers:** HIGH_BILL, MULTILINE
- **Benefit:** 10% off monthly bill for 3 months
- **Eligible customers:** tenure of 12 months or more, MonthlyCharges above 70, no payment default in last 6 months
- **Not eligible:** Customers already on a discount
- **Approval:** Agent
- **Agent script:** "You've been with us {tenure} months and we'd like to reward that with 10% off your next 3 bills."

### OFF-HOUSEHOLD-09 — Extra Line and Household Savings

- **Addresses drivers:** SINGLE_HOUSEHOLD
- **Benefit:** Add a second phone line (PH-2) with the extra line free for 3 months, or refer a friend and both get 10 bill credit
- **Eligible customers:** Partner = No and Dependents = No, PhoneService = Yes
- **Approval:** Agent
- **Note:** Never ask the customer about marital or family status to qualify for this offer. Offer it based on account data only and present it as available to everyone.

### OFF-SENIOR-10 — Senior Care Programme

- **Addresses drivers:** SENIOR
- **Benefit:** Dedicated senior helpline, large-print or assisted billing, ADD-TSP free for 3 months, simplified plan walkthrough by phone
- **Eligible customers:** SeniorCitizen = 1
- **Approval:** Agent
- **Note:** Offer as a service, not as a discount tied to age. Offer to all customers who ask for assisted support.

### OFF-BILLCLARITY-11 — Bill Clarity and Reminders

- **Addresses drivers:** PAPERLESS_BILLING, ECHECK_PAYMENT
- **Benefit:** Bill walkthrough call, SMS and app payment reminders 5 days before due date, itemised bill explanation, one-time 5 goodwill credit if a billing error is found
- **Eligible customers:** PaperlessBilling = Yes
- **Approval:** Agent

### OFF-STREAM-12 — Entertainment Boost

- **Addresses drivers:** NO_STREAMING
- **Benefit:** ADD-STV or ADD-SMV free for 3 months (customer chooses one), then 10 per month unless cancelled
- **Eligible customers:** InternetService is DSL or Fiber optic and the chosen streaming add-on = No
- **Approval:** Agent
- **Note:** Disclose the post-trial charge and obtain explicit consent.

### OFF-CROSSSELL-13 — Add Internet to Phone

- **Addresses drivers:** NO_INTERNET
- **Benefit:** DSL Internet (NET-DSL) first 3 months at half price, free installation
- **Eligible customers:** InternetService = No and PhoneService = Yes
- **Approval:** Agent

### OFF-GENERAL-00 — General Retention Call

- **Addresses drivers:** GENERIC
- **Benefit:** Retention desk call to understand the customer's concern, followed by the closest approved offer above. One-time goodwill credit of up to 10 allowed.
- **Eligible customers:** Any customer flagged at risk with no specific driver match
- **Approval:** Agent

---

## 6. Retention Rules and Guardrails

### 6.1 Discount Limits

| Role | Maximum discount or credit per customer |
|---|---|
| Retention agent | 15% of monthly bill or 20 one-time credit |
| Team lead | 25% of monthly bill or 50 one-time credit |
| Retention manager | Up to 40% or 100, with written justification |

### 6.2 Stacking Rules

- A customer may receive at most **2** retention offers at the same time.
- OFF-LOYAL-08 and OFF-FIBER-03 Option B cannot be combined.
- Free trials (OFF-SECURITY-04, OFF-TECHSUPPORT-05, OFF-STREAM-12) count as one offer, and OFF-PROTECT-06 replaces OFF-SECURITY-04.
- A customer who accepted a retention offer in the last 90 days needs manager approval for another.

### 6.3 Risk Handling by Churn Probability

| Churn Probability | Action |
|---|---|
| Below 0.40 | No action, regular communication only |
| 0.40 to 0.64 | Proactive offer via app, SMS or email |
| 0.65 to 0.84 | Outbound call by retention agent |
| 0.85 and above | Priority call by senior agent, manager approval available |

### 6.4 Fairness and Sensitive Attributes

- `gender` must never influence which offer is recommended or the price offered.
- `SeniorCitizen`, `Partner` and `Dependents` may trigger a service or support offer only as described in Section 5. They must not be used to reduce a customer's benefits or raise prices.
- Never tell the customer which attribute drove the churn prediction.

### 6.5 Consent and Compliance

- Contact customers only on channels they have opted in to.
- Respect Do Not Disturb preferences and permitted calling hours (9:00–21:00).
- State all charges, trial end dates and contract terms before the customer accepts.
- Record consent for any plan change or add-on.
- Never promise anything beyond the approved offers in this document.
- Never reveal the model score, SHAP values or internal risk labels to the customer.

### 6.6 Escalation Path

1. Retention agent
2. Team lead (offer needed above agent limit)
3. Retention manager (high-value customer, or complaint caused by company fault)
4. Customer Experience Head (regulatory complaint or legal threat)

If a customer reports a service fault, billing error or repeated problems, the agent must raise a support ticket first.
The model does not have complaint data, so these cases are found by the agent, not by the prediction.

---

## 7. Cancellation and Exit Process

- Request channels: [Call, app, store]
- Notice period: [X days]
- Early termination fee: [Amount or formula] for One year and Two year contracts, none for Month-to-month
- Retention attempt: one structured retention conversation is allowed. If the customer declines, process the request without further pressure.
- Final bill and refund timeline: [X working days]
- Number porting code issued within [X hours] of request.

---

## 8. Customer Support Information

| Channel | Details | Hours |
|---|---|---|
| Phone | [Number] | 24x7 |
| App chat | [App name] | 24x7 |
| Email | [Email] | Response within 24 hours |
| Retail store | [Locator link] | [Store hours] |
| Grievance officer | [Name, email] | Mon–Fri |

---

## 9. Frequently Asked Questions (Agent Reference)

**Q: A month-to-month customer says the price is too high.**
A: Offer OFF-CONTRACT-01 (credit for committing), and if on Fiber optic also OFF-FIBER-03. Maximum 2 offers.

**Q: A customer on Electronic check keeps missing due dates.**
A: Offer OFF-PAYMENT-02 and OFF-BILLCLARITY-11.

**Q: A fibre customer says internet is slow.**
A: Raise a support ticket first, then offer OFF-FIBER-03 Option A (speed and router check).

**Q: Can I offer a discount to a customer with unpaid dues?**
A: No. Resolve dues or arrange a payment plan first.

**Q: The customer wants a competitor's price match.**
A: Price matching is not an approved offer. Use Section 5 offers, or escalate to the Retention Manager.

**Q: A customer has no internet and no phone driver matches.**
A: Use OFF-CROSSSELL-13 or OFF-GENERAL-00.

---

## 10. RAG Retrieval Notes (for developers)

- Chunk by `###` headings so each offer (Section 5) is one retrievable unit. Keep Section 4 as its own chunk set per table row.
- Build the query from the top churn-increasing SHAP features, translated to plain language, for example: "month-to-month contract, electronic check payment, no tech support, fiber optic".
- Also pass the Driver Tags (such as `CONTRACT_MTM ECHECK_PAYMENT NO_TECHSUPPORT`) as metadata filters or keywords. This improves hybrid retrieval.
- After retrieval, check each offer's **Eligible customers** line against the customer's actual column values before showing it.
- Include `Offer ID` and the section name in the output so each recommendation can be traced to the source.
- Re-index whenever this document changes. Store the document version in the vector store metadata.
- If no retrieved offer matches the customer's eligibility, return OFF-GENERAL-00 or "Escalate to retention manager" rather than inventing an offer.
- Data quality: `TotalCharges` is blank for the 11 rows with tenure 0. Impute 0 or MonthlyCharges before scoring.