flag1 = "src_train_normal_cls"

flag2 = "trainStmMain"

flag3 = "trainStmJmmdMain"


flag = flag1
# flag = flag2   # trainStmMain
# flag = flag3   # trainStmJmmdMain



if flag == flag1:
    from normal_cls.trainNormalCls import trainNormalClsMain
    trainNormalClsMain()
elif flag == flag2:
    from Stm.TRAIN.trainStm import train_stm_main
    train_stm_main()
elif flag == flag3:
    from stm_jmmd.trainStmJmmd import trainStmJmmdMain
    trainStmJmmdMain()
else:
    raise RuntimeError(f"flag:{flag} is invalid!")