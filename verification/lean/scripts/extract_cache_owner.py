"""Check the shallow endgame calls that forward the current worker's cache."""
import re
from cache_owner_mir import Body
from mir_common import CALL, checked

END = "search-endgame-nws-"


def targets(fn):
    fn = re.sub(r"^(shallow_search(?:_moves?)?)::<(?:5|6|EMPTIES)>$", r"\1", fn)
    if re.fullmatch(r"EndGameCache::<Shallow>::(?:slot|probe|store)", fn):
        return "shallow" + fn.split("::")[-1].capitalize(), 0
    return {"shallow_search": ("shallow", 3), "shallow_search_move": ("shallowChild", 4),
            "shallow_search_moves": ("shallowMoves", 6)}.get(fn)


def check_borrow_uses(body):
    arguments = re.findall(r"(_\d+): ([^,)]*)",body.signature)
    locals_ = re.findall(r"^\s*let (?:mut )?(_\d+): (.*);$",body.source,re.M)
    cache_regs = {reg for reg,ty in arguments+locals_ if "EndGameCache" in ty}
    checked(cache_regs,body.stem+": missing cache borrow operands")
    for _,statement in body.ops:
        if not (cache_regs & set(re.findall(r"_\d+",statement))):
            continue
        if statement.startswith(("StorageLive(", "StorageDead(", "FakeRead(", "PlaceMention(", "AscribeUserType(")):
            continue
        call = re.fullmatch(CALL,statement)
        if call:
            target = targets(call[2])
            checked(target is not None,body.stem+": a cache reference escaped to "+call[2])
            if call[1] in cache_regs:
                raise ValueError(body.stem + ": untracked cache borrow producer")
            used = [i for i,operand in enumerate(call[3].split(", "))
                    if cache_regs & set(re.findall(r"_\d+",operand))]
            checked(not used or used==[target[1]],body.stem+": unexpected second reference argument")
            continue
        pattern = (r"(_\d+) = &(?:mut )?(?:\(\*(_\d+)\)|\(\(\*(_\d+)\)\.[01]: "
                   r"search::endgame::cache::EndGameCache<search::endgame::cache::(?:Deep|Shallow)>\));")
        alias=re.fullmatch(pattern,statement)
        checked(alias and alias[1] in cache_regs and (alias[2] or alias[3]) in cache_regs,
                body.stem+": cache reference escaped or aliased a foreign local: "+statement)


def routing(dump, stem):
    body = Body(dump, stem)
    check_borrow_uses(body)
    seeds = {body.arg("sc"): "shallow"}
    sites = []
    for pc, fn, args, _ in body.calls:
        target = targets(fn)
        if target is not None:
            _, index = target
            checked(body.resolve(args[index], seeds) == "shallow", f"foreign receiver in {stem}: {fn}")
            sites.append(pc)
    checked(sites, f"no shallow cache calls in {stem}")
    return sites
