from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

def check_contract_updates():
    return {"new": 2, "modified": 1, "deleted": 0}

def analyze_contracts():
    return

def send_report(report):
    print(report)

clm_assistant = AssistantAgent(
    name="contractagent",
    system_message="you are a contract lifecycle management assistant"
)

user_proxy = UserProxyAgent(
    name="manager",   
)

groupchat = GroupChat(agents=[user_proxy, clm_assistant], messages=[])
manager = GroupChatManager(groupchat=groupchat)

def daily_run():
    stats = check_contract_updates()  
    findings = analyze_contracts()   
    report = findings
    send_report(report)

user_proxy.initiate_chat(
    manager,
    message="run today's contract lifecycle check."
)


daily_run()
