# Solution adoption metrics

This sample adds an ID to the description of each CloudFormation stack that it deploys, so that AWS can measure how the
sample is used and improve it.

## What is captured

The description of each stack holds:

- the name of the sample
- the ID of the sample, which starts with `uksb-` and is the same for every user
- the names of the parts that the stack deploys, for example `search`

For example: `Physical AI Toolchain for Autonomous Vehicles on AWS (uksb-…) (tag: search)`.

The sample itself sends nothing. Your drives, models, results and settings are not in the description.

AWS may collect and use anonymous operational metrics related to your use of this AWS Content. AWS will not access Your
Content, as defined in the [Online Customer Agreement](https://aws.amazon.com/agreement/). The data collection is
subject to the [AWS Privacy Policy](https://aws.amazon.com/privacy/).

## Turn it off

1. In `pai.toml`, set:

   ```toml
   [global]
   solution_adoption_metrics = false
   ```

   To turn it off without `pai.toml`, run `export PAI_SOLUTION_ADOPTION_METRICS=false` in the shell of each deploy.

2. Deploy. If you deployed before, this updates your stacks:

   ```bash
   pai infra deploy --all
   ```

3. Check: in the [CloudFormation console](https://console.aws.amazon.com/cloudformation/), no description of a
   `PhysicalAiAuto` stack contains `uksb-`.
