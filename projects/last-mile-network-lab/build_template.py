"""Build a CloudFormation template that runs analysis.py in AWS Lambda.

Usage: python build_template.py lambda_bundle.py ROLE_ARN > template.json
lambda_bundle.py is analysis.py followed by lambda_handler.py in one file
(CloudFormation inline code must be a single file). ROLE_ARN needs only basic
Lambda execution (CloudWatch Logs); the dataset bucket is read anonymously.
"""
import json, sys

code = open(sys.argv[1]).read()
role = sys.argv[2]
t = {"AWSTemplateFormatVersion": "2010-09-09", "Resources": {"Fn": {"Type": "AWS::Lambda::Function", "Properties": {
    "FunctionName": "lastmile-network-lab", "Runtime": "python3.12", "Handler": "index.handler",
    "Role": role, "Timeout": 900, "MemorySize": 10240, "EphemeralStorage": {"Size": 10240},
    "Code": {"ZipFile": code}}}}}
print(json.dumps(t))
