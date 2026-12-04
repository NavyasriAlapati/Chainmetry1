import json
from unittest.mock import Mock
import pytest
import requests
from chainmetry import alert_ai as ai

S={'shipment_id':'S1','risk_probability':.75,'alert':True,'reasons':[]}
P={'actions':[]}

@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv('CHAINMETRY_LLM_PROVIDER','gemini')
    monkeypatch.setenv('GEMINI_API_KEY','fake-test-key')
    monkeypatch.setenv('CHAINMETRY_GEMINI_MODEL','gemini-2.5-flash-lite')
    response=Mock()
    post=Mock(return_value=response)
    monkeypatch.setattr(requests,'post',post)
    return response,post

def payload(text, finish='STOP'):
    return {'candidates':[{'finishReason':finish,'content':{'parts':[{'text':text}]}}]}

def test_success(setup):
    response,post=setup
    response.json.return_value=payload('{"risk":1,"explanation":0,"action":0}')
    result=ai.compose(S,P,.29,use_llm=True)
    assert result.mode=='LLM-assisted' and '75.00%' in result.text
    args,kwargs=post.call_args
    assert args[0]=='https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent'
    assert kwargs['headers']['x-goog-api-key']=='fake-test-key'
    assert 'fake-test-key' not in json.dumps(kwargs['json'])
    assert 'shipment_id' not in json.dumps(kwargs['json'])

@pytest.mark.parametrize('text,finish',[('{"risk":9,"explanation":0,"action":0}','STOP'),('{"risk":0,"explanation":0,"action":0,"extra":1}','STOP'),('{"risk":0,"explanation":0,"action":0}','MAX_TOKENS'),('bad','STOP')])
def test_rejected(setup,text,finish):
    response,_=setup; response.json.return_value=payload(text,finish)
    assert ai.compose(S,P,.29,use_llm=True).mode=='Rule-based fallback'

def test_network_failure(setup):
    _,post=setup; post.side_effect=requests.Timeout('secret')
    r=ai.compose(S,P,.29,use_llm=True)
    assert r.mode=='Rule-based fallback' and 'secret' not in r.text

def test_no_consent(setup):
    _,post=setup; assert ai.compose(S,P,.29).mode=='Rule-based'; post.assert_not_called()

def test_missing_key(setup,monkeypatch):
    _,post=setup; monkeypatch.delenv('GEMINI_API_KEY'); assert ai.compose(S,P,.29,use_llm=True).mode=='Rule-based fallback'; post.assert_not_called()

def test_openai_dispatch(monkeypatch):
    monkeypatch.setenv('CHAINMETRY_LLM_PROVIDER','openai')
    monkeypatch.setattr(ai,'request_openai_choices',lambda bank:'{"risk":0,"explanation":0,"action":0}')
    assert ai.compose(S,P,.29,use_llm=True).mode=='LLM-assisted'
