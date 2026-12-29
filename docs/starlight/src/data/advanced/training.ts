import { scenarios } from '../concepts/scenarios';
import type { CaseId, Concept } from '../concepts/types';

const learning: Record<CaseId, { title: string; description: string; inspect: string; stateNote: string; takeaway: string }> = {
  tickets: {
    title: 'Fit the ticket tasks and keep the learned field state',
    description: 'Constructing TicketModel selects the architecture. Fitting teaches its escalation and resolution objectives from the available conversation, while learning field state from training data.',
    inspect: `products = model.profiled.learned("/product")["labels"]
duration_statistics = model.profiled.learned("/hours_to_resolve")["raw"]`,
    stateNote: 'The product vocabulary and the hidden duration target’s numeric statistics are learned state. The resolution statistics use historical labels without embedding those labels as context.',
    takeaway: 'Text learns its words from the conversations, together with the other ticket fields. How rare each word is belongs to the learned state as well.',
  },
  churn: {
    title: 'Choose architecture and fit defaults separately',
    description: 'The constructor’s small preset chooses the network. Selecting a fit preset separately chooses an optimizer and training policy without changing the subscriber schema or its labels.',
    inspect: `plans = model.profiled.learned("/plan")["labels"]
usage_statistics = model.profiled.learned("/monthly_usage/minutes")["raw"]`,
    stateNote: 'Validation and test reuse the training vocabulary and numeric statistics. They do not admit evaluation plan labels or refit normalization to the evaluation population.',
    takeaway: 'The bundled fit recipe uses eight epochs and averages the weights. It stops early only if you ask it to. Test cancellation risk on held-out subscriber decisions whose outcome windows are complete.',
  },
  demand: {
    title: 'Learn separate numeric state for history and horizon targets',
    description: 'Historical sales provide context, while units on each supplied horizon week provide supervision. Fitting updates one network across these observation rows and target positions.',
    inspect: `history_statistics = model.profiled.learned("/history/units_sold")["raw"]
target_statistics = model.profiled.learned("/horizon/units_sold")["raw"]`,
    stateNote: 'The two units_sold fields have different addresses and their own statistics. A shared leaf name does not merge their training state.',
    takeaway: 'A test row still contains the forecast dates and planned promotions that were known at its forecast origin. Supply observed units only as hidden labels; score the horizons that matter to the planning decision.',
  },
  credit: {
    title: 'Evaluate a trained risk model on held-out applications',
    description: 'The default label supplies supervision; account and inquiry histories supply context. Fitting can select a model with validation data, and test measures its behavior on a separate application population.',
    inspect: `account_types = model.profiled.learned("/accounts/account_type")["labels"]
amount_statistics = model.profiled.learned("/requested_amount")["raw"]`,
    stateNote: 'Inspect the training categories and requested-amount scale. A saved model restores this state; constructing CreditModel again would create a new network and fresh field state.',
    takeaway: 'The small fit preset trains for eight epochs and keeps the final, averaged weights. Pass checkpoint=rf.Checkpoint(keep="best") to end with the epoch of the best validation loss instead. Evaluate the score and the application policy separately on the intended population; validation selection is not a test result.',
  },
  maintenance: {
    title: 'Train from asset snapshots, then reuse the learned encodings',
    description: 'Learning updates the network and field-owned resources from training snapshots. Validation and test evaluate failure risk using the state learned from those snapshots.',
    inspect: `vibration_statistics = model.profiled.learned("/sensor_readings/vibration")["raw"]
known_parts = model.profiled.learned("/work_orders/parts_replaced")["labels"]`,
    stateNote: 'Numeric normalization and the parts vocabulary travel with the weights. An empty observed parts set remains different from a missing work-order collection.',
    takeaway: 'A second ordinary fit starts a new optimizer run from the current model state. To carry on a run that was cut short, give fit a checkpoint with a path and resume=True.',
  },
  claims: {
    title: 'Train and evaluate payout and fraud at claim depth',
    description: 'Each supplied claim has two hidden objectives. Both train with policy and invoice context, while retaining their own answer types and evaluation meaning.',
    inspect: `causes = model.profiled.learned("/claims/cause")["labels"]
payout_statistics = model.profiled.learned("/claims/paid_amount")["raw"]`,
    stateNote: 'The payout statistics summarize the claim-level training labels. Hash provider identifiers do not build a persistent provider vocabulary.',
    takeaway: 'Read payout errors in the label’s currency units and evaluate fraud probabilities separately. One joint validation loss does not replace checking both outcomes on held-out policy reviews.',
  },
};

export const training: Concept = {
  id: 'training',
  title: 'Training and learned state',
  description: 'Distinguish construction, fitting, evaluation, model artifacts, and full training-state resume.',
  intro: [
    'A schema constructs an untrained network. Fitting first measures the training data, then changes the network’s parameters using training observations and hidden answers. Prediction uses that fitted state on new observations.',
    'The examples assume the selected class definition and application-prepared labeled splits, and serve to illustrate API calls. The saved-model step follows fitting; constructing a schema alone does not produce a useful trained predictor.',
  ],
  principles: [
    {
      title: 'Learning includes more than weights',
      text: 'Field-owned state includes learned vocabularies and numeric normalizers. relflow measures both from the training data before the first step, and training admits labels that were not in it. Validation, test, and prediction reuse their fitted state instead of learning an evaluation vocabulary or distribution.',
    },
    {
      title: 'Fitting and evaluation have different jobs',
      text: 'Fit learns and can use validation metrics for model selection. Validate and test evaluate their corresponding splits without training the model. Reserve test for the population and decisions you intend to report, with labels unavailable as inputs.',
    },
    {
      title: 'Architecture and fit presets are independent',
      text: 'The constructor’s preset chooses architecture defaults. fit(preset=...) independently selects optional training defaults. Explicit settings always override preset values. The bundled fit recipes use eight epochs and average the weights; rf.Checkpoint adds early stopping and keeps the best epoch.',
    },
    {
      title: 'Saving a model is different from resuming a run',
      text: 'model.save and rf.load preserve the schema, parameters, field state, and processors. A second ordinary fit starts a new optimizer run. Carrying on a run needs the checkpoint that fit wrote for it; a model.save artifact does not contain the optimizer’s state.',
    },
    {
      title: 'Processors are found by name',
      text: 'A saved model names its processors by their import path rather than holding their code. Keep them in a module that can be imported where the model is loaded.',
    },
  ],
  examples: scenarios.map((scenario) => ({
    caseId: scenario.id,
    title: learning[scenario.id].title,
    description: learning[scenario.id].description,
    blocks: [
      {
        label: 'Construct, fit, and evaluate on prepared splits',
        lang: 'python',
        code: `import relflow as rf

model = ${scenario.modelClass}(preset="small")
model.fit(
    "${scenario.id}/train.parquet",
    validate="${scenario.id}/validation.parquet",
    preset="small",
)
validation_metrics = model.validate("${scenario.id}/validation.parquet")
test_metrics = model.test("${scenario.id}/test.parquet")`,
        note: 'Use the selected class definition. fit already evaluates validation data while training; the separate validate call shows how to evaluate fitted state explicitly. Returned metrics are not filled in by this illustration.',
      },
      {
        label: 'Inspect fitted field state',
        lang: 'python',
        code: learning[scenario.id].inspect,
        note: learning[scenario.id].stateNote,
      },
      {
        label: 'Save the fitted model and score new records after loading',
        lang: 'python',
        code: `model.save("artifacts/${scenario.id}.rf")
trained = rf.load("artifacts/${scenario.id}.rf")
result = trained.predict("${scenario.id}/requests.parquet")`,
        note: 'Prediction records omit every target answer; result is an eager Polars frame. This loads model state for prediction and does not resume the earlier optimizer run.',
      },
      ...(scenario.id === 'maintenance' ? [{
        label: 'Carry on a run that was cut short',
        lang: 'python' as const,
        code: `model.fit(
    "maintenance/train.parquet",
    validate="maintenance/validation.parquet",
    epochs=30,
    checkpoint=rf.Checkpoint(path="runs/maintenance", resume=True),
)`,
        note: 'The same command starts the run and carries it on. It writes last.rf into its path after every epoch; with resume=True, a run that finds one there goes on from it, as if it had never stopped. epochs is the run’s total, including those already done.',
      }] : []),
    ],
    takeaway: learning[scenario.id].takeaway,
  })),
  takeaway: 'Keep architecture configuration, fitted model state, and optimizer-run state distinct. Validate the model you will actually use, and preserve its data boundaries and resource requirements when loading it elsewhere.',
  links: [
    { label: 'Resume checkpoints and version learned state', href: '/advanced/checkpoints-and-state/' },
    { label: 'Compare data with a profile', href: '/advanced/profiles/' },
    { label: 'Manage an online vocabulary', href: '/advanced/online-vocabulary/' },
    { label: 'Inspect training, persistence, and mutation APIs', href: '/api-map/' },
    { label: 'Read prediction types and nested output', href: '/concepts/runtime/' },
    { label: 'Review measured protocols and their limits', href: '/evidence/' },
  ],
};
