import gradio as gr
# 售后客服助手骨架（下午拼工具 1 查订单用）
# 用法：把这个文件放进 ai-vision 文件夹，改名成 service_agent.py 再动手
# 骨架照 agent8_rag.py 的样子搭好了，你下午只填第 2 区 get_order 的 TODO

# ============ 1. 进货区 import ============
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from datetime import date #从里面取出date
import chromadb
from motor_data import FAULT_CODES, SPARES, REPAIRS
# ===== 备块：把《售后政策》7 条切成 7 块 =====
chunks = [
    "第1条 安全第一：拆机、换件前必须断电、挂牌；带电操作一律转人工。",
    "第2条 故障代码先定性：E01过热停机、E02过载跳闸、E03异响振动、E04无法启动。",
    "第3条 先查后拆：按故障代码表给的排查顺序一步步查，查完再决定换不换件，不凭感觉拆机。",
    "第4条 易损件有更换周期：轴承、碳刷、皮带按运行时长定期换，到期未换先提醒。",
    "第5条 维修时限：一般故障48小时内修复；缺件等件要先报预计到货时间。",
    "第6条 修后质保：同一故障点维修后90天内复发，免费返修。",
    "第7条 兜底：查不到记录、把握低时，先查账本核对，核对不上转人工，不直接下结论。",
]

# ===== 建库、存块 =====
client = chromadb.Client()
collection = client.create_collection("service_policy")
collection.add(documents=chunks, ids=["p1", "p2", "p3", "p4", "p5", "p6", "p7"])#坐标库里找坐标 add存了两样原文给模型读，坐标 留个检索比距离


# ============ 2. 工具区（今天下午就拼这一个） ============
@tool
def get_fault_code(code: str) -> str:
    """查故障代码:报故障代码问这是什么故障,什么原因,按什么顺序查时用这个工具,参数故障代码,比如E003."""
    # TODO 下午你来填，照 get_screw_length 的思路，三步：
    # 1. for order in ORDERS: —— 一单一单翻账本
    # 2. if order["订单号"] == order_id: —— 对上号了就 return 一段话：
    #    把顾客、型号、签收日期、状态拼进去报给顾客
    # 3. 整个 for 翻完都没对上，return "没有这个订单" —— 查不到不许编
    for fault in FAULT_CODES:
        if fault["代码"] == code:
            return f"故障{code}：{fault['故障']}，可能原因{fault['可能原因']}，排查顺序{fault['排查顺序']}，需要备件{fault['备件']}"
    return "没有这个故障代码"


@tool
def search_manual(question: str)->str:
    """查维修手册原文:问维修时限、修后质保、安全要求等手册规定时用这个工具,参考是问题原文"""
    result = collection.query(query_texts=[question],n_results=7)
    return "\n".join(result["documents"][0])#串成一段模型，retur 个模型
@tool
def check_spare_part(part: str) -> str:
    """查备件:报备件名有没有货、库存多少、多少钱、几天到货时用这个工具,参数是备件名,比如轴承."""
    for spare in SPARES:
        if spare["备件"] == part:
            if spare["库存"]> 0:
                return f"备件{part}:规格{spare['规格']},库存{spare['库存']},单价{spare['单价']},到货{spare['到货天数']}天"
            else:
                return f"备件{part}:规格{spare['规格']},现在没货,到货需要{spare['到货天数']}天"
    return "没有这个备件"

@tool

def get_repair_history(code: str) -> str:
    """查维修记录:报故障代码问这个故障以前修没修过、修过几次、上次是什么时候修的、要不要免费修时用这个工具,参数是故障代码,比如E03."""
    found = []
    for repair in REPAIRS:
        if repair["故障代码"] == code:
            found.append(f"{repair['编号']} {repair['日期']} 换{repair['更换备件']},修了{repair['维修天数']}天,费用{repair['费用']}元")
    if found:
        return "\n".join(found)
    return "没有这个故障的"                




     

tools = [get_fault_code,search_manual,check_spare_part,get_repair_history]
# ============ 3. 模型区 ============
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key="把你的key粘贴到这里",
)
llm_with_tools = llm.bind_tools(tools)

# ============ 4. 节点和分流（照 agent8 原样，不用改） ============
def chatbot(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def route(state: MessagesState):
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", route)
builder.add_edge("tools", "chatbot")
graph = builder.compile()

# ============ 5. 开聊（先用命令行版跑通工具，Gradio 后面再包） ============
messages = [SystemMessage(content="你是车间设备维修助手，负责三相异步电动机的故障咨询。问故障代码是什么、什么原因、怎么排查时，先用 get_fault_code 查故障代码表再回答；问维修时限、修后质保、安全要求等规定时，先用 search_manual 查维修手册再回答。引用维修手册时，必须写明依据第几条。只照账本和手册说，查不到就说查不到、建议转人工，不要编造,问备件有没有货、多少钱、几天到货时,先用check,查到维修历史后，必须主动查手册并下结论：算间隔天数、按第 6 条判断是否免费返修并写明依据，不要反问顾客要不要查。查不到记录或备件时，按第 7 条建议转人工，不要把问题踢回顾客。回答排查顺序、注意事项时，必须写明依据第几条。备件信息报全：规格、库存、单价、到货天数；账本里有的不许说没查到")]

def chat(user_input, history):
    global messages
    messages.append(HumanMessage(content=user_input))
    result = graph.invoke({"messages": messages})
    messages = result["messages"]
    return messages[-1].content

if __name__ == "__main__":
    demo = gr.ChatInterface(fn=chat, title="设备维修助手")
demo.launch(server_name="0.0.0.0", server_port=7860)


